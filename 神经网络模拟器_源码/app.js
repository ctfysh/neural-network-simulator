/* ================= 全局状态 ================= */
let net = new Net();               // 当前网络（MLP 实例，序列模式下指向 seq）
let seq = null;                    // 序列模型实例（RNN/LSTM/GRU）
let netType = 'mlp';               // mlp | rnn | lstm | gru
let mode = 'edit';                 // edit | run
const S = { dragging: null, linking: null, hover: null, selEdge: null };
let data = { xs: [], ys: [], inDim: 1, outDim: 1, task: 'regression' };
const SEQ_TASKS = ['next', 'sine', 'multiseq'];
const DIM_TASKS = ['multi', 'multiseq'];
const DIM_STORE = { multi: [3, 2], multiseq: [2, 2] };
let dimShownTask = null;           // 当前显示维度输入框的任务名（非维度任务为 null）
function dimClamp(v, dflt) {
  let n = Math.round(+v);
  if (!Number.isFinite(n)) n = Math.round(+dflt);
  if (!Number.isFinite(n)) n = 1;
  return Math.max(1, Math.min(8, n));
}
function readTaskDims(task) {
  const dflt = DIM_STORE[task] || [1, 1];
  const inEl = document.getElementById('data-indim'), outEl = document.getElementById('data-outdim');
  const inDim = dimClamp(inEl.value, dflt[0]);
  const outDim = dimClamp(outEl.value, dflt[1]);
  inEl.value = String(inDim); outEl.value = String(outDim);
  DIM_STORE[task] = [inDim, outDim];
  return [inDim, outDim];
}
let lossHistory = [];
let training = false, stopFlag = false;
const isSeq = () => netType !== 'mlp';
const NODE_R = 18;               // 统一神经元半径：MLP 节点与时间展开的单元、输入/输出均同尺寸

const cv = document.getElementById('cv'), ctx = cv.getContext('2d');
const cvLoss = document.getElementById('cv-loss'), ctxL = cvLoss.getContext('2d');
const cvSig = document.getElementById('cv-signal'), ctxS = cvSig.getContext('2d');

function fitCanvas(c) {
  const r = c.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  c.width = r.width * dpr; c.height = r.height * dpr;
  c.getContext('2d').setTransform(dpr, 0, 0, dpr, 0, 0);
  c._w = r.width; c._h = r.height;
}
function fitAll() { fitCanvas(cv); fitCanvas(cvLoss); fitCanvas(cvSig); drawAll(); }
window.addEventListener('resize', () => { SIG.probe = null; fitAll(); });

/* ================= 自动布局 ================= */
function autoLayout() {
  if (isSeq() || !net || typeof net.order !== 'function') return;
  const ord = net.order();
  const byLayer = {};
  ord.forEach(n => { (byLayer[n.layer] = byLayer[n.layer] || []).push(n); });
  const keys = Object.keys(byLayer).map(Number).sort((a, b) => a - b);
  const W = cv._w || 800, H = cv._h || 500;
  const padX = 70, padY = 50;
  const nLayers = keys.length;
  keys.forEach((k, li) => {
    const nodes = byLayer[k];
    const x = nLayers === 1 ? W / 2 : padX + li * (W - 2 * padX) / (nLayers - 1);
    const gap = (H - 2 * padY) / Math.max(1, nodes.length - 1 || 1);
    nodes.forEach((n, i) => {
      n.x = x;
      n.y = nodes.length === 1 ? H / 2 : padY + i * gap;
    });
  });
}

/* ================= 绘制画布 ================= */
function edgeColor(w) {
  const a = Math.min(1, Math.abs(w) / 2 + 0.15);
  return w >= 0 ? `rgba(37,99,235,${a})` : `rgba(239,68,68,${a})`;
}
let drawAll = function () {
  if (!cv._w) return;
  ctx.clearRect(0, 0, cv._w, cv._h);
  if (isSeq()) { drawSeq(); return; }
  // 连线
  for (const e of net.edges) {
    const a = net.getNode(e.from), b = net.getNode(e.to);
    if (!a || !b) continue;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    const mx = (a.x + b.x) / 2;
    ctx.bezierCurveTo(mx, a.y, mx, b.y, b.x, b.y);
    ctx.lineWidth = Math.max(1, Math.abs(e.w) * 2.2);
    ctx.strokeStyle = edgeColor(e.w);
    ctx.stroke();
    // 选中态：沿曲线本身的高亮描边（不再画直线虚线）
    const selE = ED.card && ED.card.kind === 'edge' && ED.card.id === e.id;
    if (selE || S.selEdge === e.id || S.hover === 'e' + e.id) {
      const w = Math.max(1, Math.abs(e.w) * 2.2);
      ctx.beginPath();
      ctx.moveTo(a.x, a.y);
      const mx2 = (a.x + b.x) / 2;
      ctx.bezierCurveTo(mx2, a.y, mx2, b.y, b.x, b.y);
      ctx.strokeStyle = selE ? 'rgba(99,102,241,.9)' : 'rgba(99,102,241,.35)';
      ctx.lineWidth = w + (selE ? 6 : 4);
      ctx.lineCap = 'round';
      ctx.stroke();
      ctx.lineCap = 'butt';
      if (selE) {   // 选中：曲线两端加小圆点，明确“选中的是这条曲线”
        ctx.fillStyle = '#4f46e5';
        for (const t of [0.12, 0.88]) {
          const c = bez(a, { x: mx2, y: a.y }, { x: mx2, y: b.y }, b, t);
          ctx.beginPath(); ctx.arc(c.x, c.y, 2.6, 0, 7); ctx.fill();
        }
      }
    }
    // 权重标签（锁定加 🔒）
    if (mode === 'edit' || Math.abs(e.w) > 0.15) {
      ctx.fillStyle = e.lockW ? '#f59e0b' : selE ? '#4f46e5' : '#71717a';
      ctx.font = (selE ? 'bold ' : '') + '11px sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      const lx = (a.x + b.x) / 2, ly = (a.y + b.y) / 2 - 6;
      ctx.fillText(e.w.toFixed(2) + (e.lockW ? '🔒' : ''), lx, ly);
    }
  }
  // 正在拉线
  if (S.linking) {
    const a = net.getNode(S.linking.from);
    if (a) {
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(S.linking.mx, S.linking.my);
      ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
    }
  }
  // 节点
  const R = NODE_R;
  for (const n of net.nodes) {
    const col = n.type === 'in' ? '#22c55e' : n.type === 'out' ? '#f59e0b' : '#6366f1';
    ctx.beginPath(); ctx.arc(n.x, n.y, R, 0, 7);
    ctx.fillStyle = '#fff'; ctx.fill();
    ctx.lineWidth = (S.hover === n.id || (S.dragging === n.id)) ? 3 : 2;
    ctx.strokeStyle = col; ctx.stroke();
    // 激活值填充（运行态）
    if (mode === 'run') {
      const t = Math.max(-1, Math.min(1, n.v));
      ctx.beginPath(); ctx.arc(n.x, n.y, R - 3, 0, 7);
      ctx.fillStyle = t >= 0 ? `rgba(37,99,235,${0.15 + 0.5 * t})` : `rgba(239,68,68,${0.15 - 0.5 * t})`;
      ctx.fill();
    }
    // 激活值/标题
    ctx.fillStyle = '#1f1f23'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.font = '12px sans-serif';
    ctx.fillText(mode === 'run' ? n.v.toFixed(2) : (n.label || n.type[0].toUpperCase()).slice(0, 4), n.x, n.y);
    // 偏置 + 激活函数名（锁定→琥珀色，选中→靛蓝加粗）
    const selN = ED.card && ED.card.kind === 'node' && ED.card.id === n.id;
    if (selN) { ctx.beginPath(); ctx.arc(n.x, n.y, R + 5, 0, 7); ctx.strokeStyle = 'rgba(99,102,241,.6)'; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]); }
    ctx.fillStyle = n.lockBias ? '#f59e0b' : (selN ? '#4f46e5' : '#71717a');
    ctx.font = (selN ? 'bold ' : '') + '10px sans-serif';
    if (n.type !== 'in') ctx.fillText(`b=${n.bias.toFixed(2)}${n.lockBias ? '🔒' : ''}`, n.x, n.y + R + 8);
    if (n.type !== 'in') ctx.fillText(n.act + (n.locked ? '🔒' : ''), n.x, n.y - R - 7);
    if (n.label) { ctx.fillStyle = '#4f46e5'; ctx.fillText(n.label, n.x, n.y - R - 19); }
  }
}

/* ================= 序列模型渲染（时间展开） ================= */
// 布局缓存：每个时间步的单元坐标，供交互/高亮使用；io 为 x_t/y_t 节点命中区
let seqLayout = { cells: [], x: {}, y: {}, io: { x: {}, y: {} }, R: NODE_R };

function drawSeq() {
  if (!seq) return;
  const W = cv._w, H = cv._h;
  const T = seq.T, Hh = seq.H;
  const padL = 60, padR = 60, padT = 90, padB = 64;
  const cols = T;                                   // 时间步列
  const colGap = (W - padL - padR) / Math.max(1, cols - 1);
  const cellR = NODE_R;                             // 与 MLP 神经元同尺寸
  const cy = H / 2;
  seqLayout.R = cellR; seqLayout.cells = []; seqLayout.x = {}; seqLayout.y = {};
  seqLayout.io = { x: {}, y: {} };

  const gates = seq.kind === 'lstm' ? ['i', 'f', 'g', 'o'] : seq.kind === 'gru' ? ['z', 'r', 'h'] : null;
  const gCol = { i: '#22c55e', f: '#ef4444', g: '#6366f1', o: '#f59e0b', z: '#22c55e', r: '#ef4444', h: '#6366f1' };
  const gName = { i: 'i', f: 'f', g: 'g', o: 'o', z: 'z', r: 'r', h: 'h' };

  // —— 隐状态横向连线（跨时间，循环核心）——
  for (let t = 0; t < T - 1; t++) {
    const x0 = padL + t * colGap + cellR;
    const x1 = padL + (t + 1) * colGap - cellR;
    const act = seq.cache && seq.cache.hs[t + 1];
    for (let j = 0; j < Hh; j++) {
      const yy = cellY(j, Hh, cy, cellR);
      const intV = act ? act[j] : 0;
      const a = Math.min(1, Math.abs(intV) * 0.6 + 0.2);
      ctx.beginPath();
      ctx.moveTo(x0, yy);
      ctx.bezierCurveTo((x0 + x1) / 2, yy, (x0 + x1) / 2, yy, x1, yy);
      ctx.strokeStyle = intV >= 0 ? `rgba(37,99,235,${a})` : `rgba(239,68,68,${a})`;
      ctx.lineWidth = Math.max(1, Math.abs(intV) * 2.4 + 0.6);
      ctx.stroke();
    }
  }
  // —— 每个时间步单元 ——
  for (let t = 0; t < T; t++) {
    const cx = padL + t * colGap;
    // 输入 x_t
    const ix = cx, iy = padT - 28;
    seqLayout.io.x[t] = { x: ix, y: iy, r: NODE_R };
    ctx.beginPath(); ctx.arc(ix, iy, NODE_R, 0, 7);
    ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = (S.hover === 'x' + t) ? 3 : 2; ctx.strokeStyle = '#22c55e'; ctx.stroke();
    ctx.fillStyle = '#166534'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('x' + sub(t), ix, iy);
    // x → 单元 连线（接到堆叠最上方单元的顶边，避免穿过单元）
    ctx.beginPath(); ctx.moveTo(ix, iy + NODE_R); ctx.lineTo(cx, cellY(0, Hh, cy, cellR) - cellR);
    ctx.strokeStyle = 'rgba(34,197,94,.4)'; ctx.lineWidth = 1; ctx.stroke();

    // 隐藏单元（堆叠的小圆）
    for (let j = 0; j < Hh; j++) {
      const yy = cellY(j, Hh, cy, cellR);
      const key = t + '-' + j;
      seqLayout.x[key] = cx; seqLayout.y[key] = yy;
      seqLayout.cells.push({ t, j, x: cx, y: yy, r: cellR });
      const actV = seq.cache && seq.cache.hs[t + 1] ? seq.cache.hs[t + 1][j] : 0;
      // LSTM/GRU：把单元画成门控小块；RNN：普通圆
      if (seq.kind === 'rnn') {
        ctx.beginPath(); ctx.arc(cx, yy, cellR, 0, 7);
        ctx.fillStyle = '#fff'; ctx.fill();
        ctx.lineWidth = (S.hover === key) ? 3 : 2; ctx.strokeStyle = '#6366f1'; ctx.stroke();
        if (mode === 'run') fillAct(cx, yy, cellR - 3, actV);
        ctx.fillStyle = '#3730a3'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(mode === 'run' ? actV.toFixed(2) : 'h', cx, yy);
      } else {
        // 门控单元：一行 4(LSTM)/3(GRU) 个门小方块 + 状态圆
        drawGatedCell(cx, yy, cellR, t, j, actV, gates, gCol, gName);
      }
    }
    // 输出 y_t
    const ox = cx, oy = H - padB + 12;
    seqLayout.io.y[t] = { x: ox, y: oy, r: NODE_R };
    ctx.beginPath(); ctx.arc(ox, oy, NODE_R, 0, 7);
    ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = (S.hover === 'y' + t) ? 3 : 2; ctx.strokeStyle = '#f59e0b'; ctx.stroke();
    ctx.fillStyle = '#b45309'; ctx.font = '11px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('y' + sub(t), ox, oy);
    ctx.beginPath(); ctx.moveTo(cx, cellY(Hh - 1, Hh, cy, cellR) + cellR); ctx.lineTo(ox, oy - NODE_R);
    ctx.strokeStyle = 'rgba(245,158,11,.4)'; ctx.lineWidth = 1; ctx.stroke();
    // 时间步标签
    ctx.fillStyle = '#a1a1aa'; ctx.font = '10px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('t=' + t, cx, padT - 56);
  }
  // 图例（右上）
  ctx.fillStyle = '#71717a'; ctx.font = '10px sans-serif'; ctx.textAlign = 'left';
  const kindLabel = { rnn: 'RNN 循环网络', lstm: 'LSTM 长短期记忆', gru: 'GRU 门控循环' }[seq.kind];
  ctx.fillText(kindLabel + ` · ${seq.inDim}→${Hh}→${seq.outDim} · 展开${T}步`, padL, 16);
}
function cellY(j, Hh, cy, R) {
  if (Hh === 1) return cy;
  const span = R * 2.5;
  const gap = span;
  return cy - (Hh - 1) * gap / 2 + j * gap;
}
function sub(t) { const m = '₀₁₂₃₄₅₆₇₈₉'; return String(t).split('').map(c => m[+c] || c).join(''); }
function fillAct(x, y, r, v) {
  const t = Math.max(-1, Math.min(1, v));
  ctx.beginPath(); ctx.arc(x, y, r, 0, 7);
  ctx.fillStyle = t >= 0 ? `rgba(37,99,235,${0.15 + 0.5 * t})` : `rgba(239,68,68,${0.15 - 0.5 * t})`;
  ctx.fill();
}
function drawGatedCell(cx, yy, R, t, j, actV, gates, gCol, gName) {
  const gw = 11, gh = 14, gg = 3;
  const totalW = gates.length * (gw + gg) - gg;
  let gx = cx - totalW / 2;
  const gy = yy - gh / 2;
  const cache = seq.cache && seq.cache.gates[t];
  for (const g of gates) {
    let val = 0;
    if (cache) { const arr = cache[g] || (g === 'h' ? cache.hc : null); if (arr) val = arr[j]; }
    ctx.fillStyle = gCol[g];
    ctx.globalAlpha = Math.min(1, Math.abs(val) * 0.7 + 0.25);
    ctx.fillRect(gx, gy, gw, gh);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = 'rgba(255,255,255,.7)'; ctx.lineWidth = 0.5; ctx.strokeRect(gx, gy, gw, gh);
    ctx.fillStyle = '#fff'; ctx.font = '10px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(gName[g], gx + gw / 2, gy + gh / 2);
    gx += gw + gg;
  }
  // 状态圆在下方
  ctx.beginPath(); ctx.arc(cx, yy + R * 0.75, R * 0.5, 0, 7);
  ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = '#6366f1'; ctx.stroke();
  if (mode === 'run') fillAct(cx, yy + R * 0.75, R * 0.5 - 1, actV);
}

/* ================= 交互 ================= */
function getXY(ev) {
  const r = cv.getBoundingClientRect();
  const t = ev.touches ? ev.touches[0] : ev;
  return { x: t.clientX - r.left, y: t.clientY - r.top };
}
function ptSeg(px, py, x1, y1, x2, y2) {
  const dx = x2 - x1, dy = y2 - y1, L = dx * dx + dy * dy;
  const t = L ? Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / L)) : 0;
  return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
}
function hitNode(p) {
  for (const n of net.nodes) if (Math.hypot(n.x - p.x, n.y - p.y) < (n.r || 20) + 2) return n;
  return null;
}
function bez(p0, p1, p2, p3, t) {
  const u = 1 - t, a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
  return { x: a * p0.x + b * p1.x + c * p2.x + d * p3.x, y: a * p0.y + b * p1.y + c * p2.y + d * p3.y };
}
function edgePts(e) {
  const a = net.getNode(e.from), b = net.getNode(e.to), mx = (a.x + b.x) / 2;
  return [a, { x: mx, y: a.y }, { x: mx, y: b.y }, b];
}
function hitEdge(p) {
  let best = null, bd = 1e9;
  for (const e of net.edges) {
    const a = net.getNode(e.from), b = net.getNode(e.to);
    if (!a || !b) continue;
    const P = edgePts(e);
    let prev = P[0];
    for (let i = 1; i <= 24; i++) {                 // 沿曲线采样，比三段折线准
      const cur = bez(P[0], P[1], P[2], P[3], i / 24);
      const d = ptSeg(p.x, p.y, prev.x, prev.y, cur.x, cur.y);
      if (d < bd) { bd = d; best = e; }
      prev = cur;
    }
  }
  if (!best) return null;
  return bd < 8 + Math.max(1, Math.abs(best.w) * 2.2) / 2 + 4 ? best : null;  // 命中半径随线宽
}
cv.addEventListener('mousedown', ev => {
  if (ED.ctx) { ED.ctx = null; drawAll(); }
  if (isSeq()) { edCloseAll(true); return; }                               // 序列模型：结构由参数决定，不拖拽连线
  const p = getXY(ev);
  const n = hitNode(p);
  if (ev.button === 2) return;                       // 右键交给 contextmenu
  if (mode === 'edit') {
    if (n) {
      if (ev.shiftKey) { S.linking = { from: n.id, mx: p.x, my: p.y }; return; }
      if (n.locked) { edOpenNode(n, p.x, p.y); return; }
      S.dragging = n.id; S.dragMoved = false; S.downAt = { x: p.x, y: p.y };
      edOpenNode(n, p.x, p.y);
    } else {
      const e = hitEdge(p);
      if (e) { edOpenEdge(e, p.x, p.y); S.dragging = null; return; }
      edCloseAll(true);
      S.dragging = null;
    }
  } else { if (n) S.dragging = n.id; }
});
cv.addEventListener('mousemove', ev => {
  const p = getXY(ev);
  if (isSeq()) {
    // 先命中 x_t / y_t 节点（画布上下边缘），再命中隐单元格子
    let iok = null;
    const io = seqLayout.io;
    for (const t in io.x) { const q = io.x[t]; if (Math.hypot(q.x - p.x, q.y - p.y) < q.r + 4) { iok = 'x' + t; break; } }
    if (!iok) for (const t in io.y) { const q = io.y[t]; if (Math.hypot(q.x - p.x, q.y - p.y) < q.r + 4) { iok = 'y' + t; break; } }
    let hk = null;
    if (!iok) for (const c of (seqLayout.cells || [])) if (Math.hypot(c.x - p.x, c.y - p.y) < c.r + 3) { hk = c.t + '-' + c.j; break; }
    S.hover = iok || hk;
    if (iok) {
      const t = +iok.slice(1), sm = seq.samples && seq.samples[seq.si || 0];
      if (!sm) { showTip(`<b>${iok === 'x' ? '输入' : '输出'}节点</b>\n暂无数据`, p.x, p.y); }
      else {
        const start = sm.start || 0;
        if (iok[0] === 'x') {
          const xv = sm.x[t] ? sm.x[t][0] : null;
          showTip(`<b>输入 x${sub(t)}</b> · t=${t}（序列第 ${start + t} 位）\n值 = ${xv == null ? '—' : xv.toFixed(4)}`, p.x, p.y);
        } else {
          const pv = seq.cache && seq.cache.ys && seq.cache.ys[t] ? seq.cache.ys[t][0] : null;
          const tv = sm.y[t] ? sm.y[t][0] : null;
          const extra = seq.task === 'next' ? `（用于预测 x${sub(start + t + 1)}）` : '';
          showTip(`<b>输出 y${sub(t)}</b> · t=${t}${extra}\n模型预测 = ${pv == null ? '—' : pv.toFixed(4)}\n目标值 = ${tv == null ? '—' : tv.toFixed(4)}`, p.x, p.y);
        }
      }
    } else if (hk) { const [t, j] = hk.split('-').map(Number);
      const cell = seq.cache && seq.cache.hs && seq.cache.hs[t + 1];
      const g = seq.cache && seq.cache.gates && seq.cache.gates[t];
      let txt = `<b>${({ rnn: 'RNN', lstm: 'LSTM', gru: 'GRU' })[seq.kind]} 单元</b> 时间步 t=${t} · 第 ${j + 1} 个隐单元\n激活 h=${cell ? cell[j].toFixed(4) : '—'}`;
      const nm = { i: '输入门', f: '遗忘门', g: '候选状态', o: '输出门', z: '更新门', r: '重置门', h: '候选', hc: '候选' };
      if (g) txt += '\n' + Object.keys(g).filter(k => nm[k]).map(k => `${nm[k]}=${g[k][j].toFixed(3)}`).join('　');
      showTip(txt, p.x, p.y);
    } else hideTip();
    drawAll(); return;
  }
  const hn = hitNode(p); const he = hn ? null : hitEdge(p);
  S.selEdge = he ? he.id : (ED.card && ED.card.kind === 'edge' ? ED.card.id : null);
  S.hover = hn ? hn.id : (he ? 'e' + he.id : null);
  if (S.dragging != null) {
    const n = net.getNode(S.dragging);
    if (n) {
      if (S.downAt && Math.hypot(p.x - S.downAt.x, p.y - S.downAt.y) > 3) S.dragMoved = true;
      if (!n.locked && S.dragMoved) { n.x = p.x; n.y = p.y; }
    }
  } else if (S.linking) {
    S.linking.mx = p.x; S.linking.my = p.y;
  }
  drawAll();
});
cv.addEventListener('mouseup', ev => {
  const p = getXY(ev);
  if (S.linking) {
    const n = hitNode(p);
    if (n && S.linking.from != null && n.id !== S.linking.from) {
      if (!net.connect(S.linking.from, n.id)) toast('无法连接：已存在、方向不合法或会形成环');
    }
    S.linking = null;
  }
  S.dragging = null; S.dragMoved = false; drawAll();
});
cv.addEventListener('contextmenu', ev => {
  ev.preventDefault();
  if (isSeq()) return;
  edCloseAll();
  const p = getXY(ev);
  const e = hitEdge(p);
  if (e) { edOpenCtx([{ t: '权重 ' + e.w.toFixed(3), s: 'current' },
    { t: '锁定权重', a: () => e.lockW = !e.lockW }, { t: '权重归零', a: () => e.w = 0 },
    { t: '反转符号', a: () => e.w = -e.w }, { t: '随机权重', a: () => e.w = Math.round(randn() * 0.5 * 100) / 100 },
    { t: '编辑…', a: () => edOpenEdge(e, p.x, p.y) }, { t: '删除连线', a: () => net.removeEdge(e.id), d: true }], p.x, p.y); return; }
  const n = hitNode(p);
  if (n) { edOpenCtx(edCtxItemsForNode(n), p.x, p.y); return; }
  edOpenCtx([{ t: '在此新增隐藏神经元', a: () => { const nn2 = net.addNode('hid', 1, document.getElementById('arch-act').value); nn2.x = p.x; nn2.y = p.y; } },
             { t: '自动布局', a: autoLayout }, { t: '关闭菜单', s: 'current' }], p.x, p.y);
});
// 双击空白处新增隐藏节点
cv.addEventListener('dblclick', ev => {
  if (mode !== 'edit' || isSeq()) return;
  const p = getXY(ev);
  const dn = hitNode(p);
  if (dn) { startRename(dn); return; }
  const n = net.addNode('hid', 1, document.getElementById('arch-act').value);
  n.x = p.x; n.y = p.y;
  drawAll();
});

/* ================= 编辑器 DOM 层 ================= */
function edPlace(card) {
  const box = document.getElementById('ed-layer');
  let el = box.querySelector('.ed-card');
  if (!el || el._card !== card) {
    // 只在卡片对象变化（打开新卡/提交修改）时重建 DOM；同一张卡重绘只移动位置，避免打断输入或滑块拖动
    const tmp = document.createElement('div');
    tmp.innerHTML = card.html;
    const fresh = tmp.firstChild;
    fresh._card = card;
    if (el) el.replaceWith(fresh); else box.appendChild(fresh);
    fresh.addEventListener('mousedown', e => e.stopPropagation());
    fresh.onclick = ev => {
      const t = ev.target.closest('[data-act]'); if (!t) return;
      const a = t.dataset.act;
      if (a === 'close') { edCloseAll(); return; }
      if (t.tagName === 'INPUT' && t.type === 'checkbox') { edApply(card, a, t.checked); return; }
      if (t.tagName === 'BUTTON' || t.classList.contains('ed-wb')) { edApply(card, a); return; }
    };
    fresh.onchange = ev => { const t = ev.target.closest('[data-act]'); if (t && t.tagName !== 'BUTTON') edApply(card, t.dataset.act, t.value); };
    fresh.oninput = ev => { const t = ev.target.closest('[data-act="wrange"]');
      if (t) { const c = card.kind === 'edge' && net.edges.find(x => x.id === card.id); if (c) { c.w = +t.value; _drawAll(); }
               const num = fresh.querySelector('input[data-act="w"]'); if (num) num.value = (+t.value).toFixed(2); } };
    fresh.onkeydown = ev => { if (ev.key === 'Enter') ev.target.blur(); if (ev.key === 'Escape') edCloseAll(); ev.stopPropagation(); };
    el = fresh;
  }
  const r = cv.getBoundingClientRect();
  const W = el.offsetWidth || 190, Hh = el.offsetHeight || 150;
  let x = Math.min(Math.max(6, card.x), r.width - W - 6), y = Math.min(Math.max(6, card.y), r.height - Hh - 6);
  el.style.left = x + 'px'; el.style.top = y + 'px';
}
function renderEditor() {
  const box = document.getElementById('ed-layer');
  if (ED.card) edPlace(ED.card); else { const c = box.querySelector('.ed-card'); if (c) c.remove(); }
  let menu = box.querySelector('.ed-ctx');
  if (ED.ctx) {
    if (menu) menu.remove();
    menu = document.createElement('div'); menu.className = 'ed-ctx';
    menu.innerHTML = ED.ctx.items.map((it, i) => `<div class="${it.s || ''} ${it.d ? 'danger' : ''}" data-i="${i}">${it.t}</div>`).join('');
    const r = cv.getBoundingClientRect();
    menu.style.left = Math.min(ED.ctx.x, r.width - 150) + 'px'; menu.style.top = Math.min(ED.ctx.y, r.height - ED.ctx.items.length * 26 - 8) + 'px';
    menu.onclick = ev => {
      const d = ev.target.closest('[data-i]'); if (!d) return;
      const it = ED.ctx.items[+d.dataset.i];
      ED.ctx = null;                       // 只关闭菜单，保留动作可能新打开的卡片（如重命名/编辑）
      if (it.a) it.a();
      drawAll();
    };
    box.appendChild(menu);
  } else if (menu) menu.remove();
  let tip = box.querySelector('.ed-tip');
  if (TIP) {
    if (!tip) { tip = document.createElement('div'); tip.className = 'ed-tip'; box.appendChild(tip); }
    tip.innerHTML = TIP.html;
    const r = cv.getBoundingClientRect();
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.min(Math.max(4, TIP.x + 14), r.width - w - 4) + 'px';
    tip.style.top = Math.min(Math.max(4, TIP.y + 14), r.height - h - 4) + 'px';
  } else if (tip) tip.remove();
}
// 包一层 drawAll，保证每次重绘后编辑器 DOM 同步
const _drawAll = drawAll;
drawAll = function () { _drawAll(); renderEditor(); };

/* ================= 数据 ================= */
function targetFn(name, x) {
  switch (name) {
    case 'sine': return Math.sin(x * 2);
    case 'quad': return x * x;
    case 'abs': return Math.abs(x);
    case 'twosines': return Math.sin(x * 2) + 0.5 * Math.sin(x * 6);
  }
}
function syncDataControls() {
  const task = document.getElementById('data-task');
  [...task.options].forEach(o => { o.disabled = isSeq() ? !SEQ_TASKS.includes(o.value) : SEQ_TASKS.includes(o.value); });
  if (isSeq() && !SEQ_TASKS.includes(task.value)) task.value = 'sine';
  if (!isSeq() && SEQ_TASKS.includes(task.value)) task.value = task.dataset.prev || 'regression';
  const v = task.value;
  // 离开维度任务时先存档（覆盖改了框没生成、onchange 与 setNetType 三条离开路径）
  if (dimShownTask && dimShownTask !== v) DIM_STORE[dimShownTask] = readTaskDims(dimShownTask);
  if (DIM_TASKS.includes(v) && v !== dimShownTask) {
    document.getElementById('data-indim').value = String(DIM_STORE[v][0]);
    document.getElementById('data-outdim').value = String(DIM_STORE[v][1]);
  }
  dimShownTask = DIM_TASKS.includes(v) ? v : null;
  const dimDisp = DIM_TASKS.includes(v) ? 'flex' : 'none';
  document.getElementById('row-indim').style.display = dimDisp;
  document.getElementById('row-outdim').style.display = dimDisp;
  document.getElementById('row-fn').style.display = (v === 'regression' || v === 'sine') ? 'flex' : 'none';
  document.getElementById('row-noise').style.display = (v === 'binary') ? 'none' : 'flex';
  data.task = v;
}
function genData() {
  syncDataControls();
  SIG.probe = null;
  const n = +document.getElementById('data-n').value;
  const fn = document.getElementById('data-fn').value;
  const noise = +document.getElementById('data-noise').value;
  const task = document.getElementById('data-task').value;
  data.task = task;
  data.xs = []; data.ys = [];
  if (isSeq()) {
    if (task === 'multiseq') { [data.inDim, data.outDim] = readTaskDims('multiseq'); } else { data.inDim = 1; data.outDim = 1; }
    data.nSeq = Math.max(1, Math.round(n / 20));
    if (task === 'next') {
      // 一条长序列：x_{t+1} = sin(2 x_t) + 噪声
      let v = 0.3;
      for (let i = 0; i < Math.max(40, n); i++) {
        const nx = Math.sin(v * 2) + randn() * noise;
        data.xs.push([v]); data.ys.push([nx]); v = nx;
      }
    } else if (task === 'multiseq') {
      // 多维序列：各输入通道以不同频率振荡；输出通道为下一时刻值或相邻通道混合
      const inDim = data.inDim, outDim = data.outDim;
      const freqs = Array.from({ length: inDim }, (_, k) => k === 0 ? 0.3 : 0.13 / k);
      for (let s = 0; s < data.nSeq; s++) {
        const phs = Array.from({ length: inDim }, () => Math.random() * 6.28);
        const len = Math.max(12, Math.floor(Math.max(40, n) / data.nSeq));
        for (let i = 0; i < len; i++) {
          const cs = freqs.map((f, k) => Math.sin(f * i + phs[k]));
          data.xs.push(cs);
          const ys = [];
          for (let m = 0; m < outDim; m++) {
            const a = Math.floor(m / 2) % inDim;
            if (m % 2 === 0) {
              ys.push(Math.sin(freqs[a] * (i + 1) + phs[a]) + randn() * noise);
            } else {
              const b = inDim > 1 ? (a + 1) % inDim : a;
              ys.push(0.5 * cs[a] + 0.5 * cs[b] + randn() * noise);
            }
          }
          data.ys.push(ys);
        }
      }
    } else {
      for (let s = 0; s < data.nSeq; s++) {
        const ph = Math.random() * 6.28;
        const len = Math.max(12, Math.floor(Math.max(40, n) / data.nSeq));
        for (let i = 0; i < len; i++) {
          const x = -2 + 4 * i / Math.max(1, len - 1);
          data.xs.push([x]); data.ys.push([targetFn(fn, x + ph) + randn() * noise]);
        }
      }
    }
    if (seq) { buildNetwork(); }
    drawSignal(); return;
  }
  if (task === 'regression') {
    data.inDim = 1; data.outDim = 1;
    for (let i = 0; i < n; i++) {
      const x = -2 + 4 * Math.random();
      data.xs.push([x]);
      data.ys.push([targetFn(fn, x) + randn() * noise]);
    }
  } else if (task === 'multi') {
    // 多维回归：输出通道由输入通道的非线性/线性组合得到
    [data.inDim, data.outDim] = readTaskDims('multi');
    for (let i = 0; i < n; i++) {
      const xs = Array.from({ length: data.inDim }, () => -2 + 4 * Math.random());
      data.xs.push(xs);
      const ys = [];
      for (let j = 0; j < data.outDim; j++) {
        const a = Math.floor(j / 2) % data.inDim;
        if (j % 2 === 0) {
          const b = data.inDim > 1 ? (a + 1) % data.inDim : a;
          ys.push(Math.sin(xs[a]) + 0.5 * xs[b] + randn() * noise);
        } else {
          let b = (a + 2) % data.inDim;
          if (b === a && data.inDim > 1) b = (a + 1) % data.inDim;
          ys.push(0.4 * xs[a] + 0.6 * xs[b] + randn() * noise);
        }
      }
      data.ys.push(ys);
    }
  } else {
    data.inDim = 2; data.outDim = 1;
    for (let i = 0; i < n; i++) {
      const x1 = -2 + 4 * Math.random(), x2 = -2 + 4 * Math.random();
      const label = (x1 * x1 + x2 * x2) < 1.2 ? 1 : 0;
      data.xs.push([x1, x2]); data.ys.push([label]);
    }
  }
  // 若网络输入输出维度不匹配，按数据重建（空网络静默建立，不弹提示）
  const ins = net.inputs().length, outs = net.outputs().length;
  if (ins !== data.inDim || outs !== data.outDim) {
    if (ins || outs) toast(`数据维度(${data.inDim}→${data.outDim})与网络(${ins}→${outs})不一致，已按数据重建`);
    buildNetwork();
  }
  drawSignal();
}
function parseCSV(text) {
  SIG.probe = null;
  const lines = text.split(/\r?\n/).map(l => l.trim()).filter(l => l.length > 0);
  const isNum = s => s !== '' && Number.isFinite(Number(s));
  if (!lines.length) { toast('CSV 为空，导入失败'); return; }
  const raw = lines.map(l => l.split(/[,\t]/).map(s => s.trim()));
  const numericRow = r => r.every(isNum);
  let start = 0;
  // 首行含非数字单元格时视为表头；表头之后必须全是数字
  if (!numericRow(raw[0])) {
    if (raw.length > 1 && raw.slice(1).every(numericRow)) start = 1;
    else { toast('CSV 含非数字内容，导入失败'); return; }
  }
  const rows = raw.slice(start);
  if (!rows.length) { toast('CSV 没有数据行，导入失败'); return; }
  const width = rows[0].length;
  if (width < 2) { toast('CSV 每行至少需要 2 列（特征 + 目标）'); return; }
  if (!rows.every(numericRow)) { toast('CSV 含非数字内容，导入失败'); return; }
  if (!rows.every(r => r.length === width)) { toast('CSV 各行列数不一致，导入失败'); return; }
  // 输出列数可配置：多维任务读取输出个数并夹紧写回，其余任务固定 1 列输出
  const curTask = document.getElementById('data-task').value;
  const dimTask = DIM_TASKS.includes(curTask);
  const oEl = document.getElementById('data-outdim');
  let M = 1;
  if (dimTask) { M = dimClamp(oEl.value, 1); oEl.value = String(M); }
  if (width <= M) { toast(`CSV 列数(${width})必须大于输出个数(${M})，导入失败`); return; }
  const inDim = width - M;
  if (inDim > 8) { toast('CSV 输入列数超过上限 8，导入失败'); return; }
  if (isSeq() && curTask === 'next' && width !== 2) { toast('序列预测 (下一步) 仅支持 2 列 CSV；多通道请改选「多维序列」'); return; }
  const nums = rows.map(r => r.map(Number));
  const outDim = M;
  data.xs = nums.map(r => r.slice(0, inDim));
  data.ys = nums.map(r => r.slice(inDim));
  data.inDim = inDim; data.outDim = outDim;
  // 维度任务导入成功后回填维度存档与输入框，确保切回该任务时沿用导入维度
  if (dimTask) {
    DIM_STORE[curTask] = [inDim, outDim];
    document.getElementById('data-indim').value = String(inDim);
    oEl.value = String(outDim);
  }
  if (isSeq()) {
    data.task = document.getElementById('data-task').value;
    data.nSeq = 0;                      // 导入数据视为单条连续序列，逐点滑窗
    if (seq) buildNetwork();
    toast(`导入 ${rows.length} 条 · ${data.inDim}→${data.outDim}`);
    drawSignal(); return;
  }
  data.task = 'regression';
  document.getElementById('data-task').value = 'regression';
  syncDataControls();
  toast(`导入 ${rows.length} 条 · ${data.inDim}→${data.outDim}`);
  if (net.inputs().length !== data.inDim || net.outputs().length !== data.outDim) buildNetwork();
  drawSignal();
}

/* ================= 网络构建 ================= */
function buildNetwork() {
  SIG.probe = null;
  if (isSeq()) {
    const H = Math.max(1, +(document.getElementById('arch-hidden').value.split(',')[0] || 4));
    seq = new SeqNet(netType);
    seq.build(data.inDim || 1, H, data.outDim || 1);
    seq.T = Math.max(2, Math.min(30, +document.getElementById('seq-T').value || 8));
    net = seq;                                        // 统一引用，绘制/训练走 seq
    if (data.xs.length) makeSeqSamples();
    drawAll(); drawSignal();
    return;
  }
  const hidden = document.getElementById('arch-hidden').value.split(',').map(s => +s.trim()).filter(n => n > 0);
  const act = document.getElementById('arch-act').value;
  const outSel = document.getElementById('arch-outact');
  let outAct = outSel.value;
  if (outAct === 'softmax' && (data.outDim || 0) < 2) {
    toast('Softmax 输出至少需要 2 个输出节点，已改用 Linear');
    outAct = 'linear'; outSel.value = 'linear';
  }
  net.buildFromArch(data.inDim, hidden, data.outDim, act, outAct);
  autoLayout(); drawAll();
}

/* 把标量序列数据切成 (窗口→下一值) 样本；用全部序列做单步预测 */
function makeSeqSamples() {
  if (!seq) return;
  const T = seq.T;
  const flat = data.xs.map(r => r[0]);
  const tgt = data.ys.map(r => r[0]);
  const multi = data.inDim > 1 || data.outDim > 1;
  seq.series = multi ? data.xs : flat;
  seq.targetSeries = multi ? data.ys : tgt;
  seq.samples = [];
  const ts = document.getElementById('data-task').value;
  seq.task = ts;
  if (multi) {
    // 多维序列：保留整行（多通道），切分方式与 sine 相同
    const per = data.nSeq ? Math.max(4, Math.floor(data.xs.length / Math.max(1, data.nSeq))) : 1;
    for (let s = 0; s + T <= data.xs.length; s += per) {
      seq.samples.push({ x: data.xs.slice(s, s + T), y: data.ys.slice(s, s + T), start: s });
    }
  } else if (ts === 'next') {
    for (let s = 0; s + T < flat.length; s++) {
      seq.samples.push({
        x: flat.slice(s, s + T).map(v => [v]),
        y: tgt.slice(s + 1, s + T + 1).map(v => [v]),
        start: s
      });
    }
  } else {
    // sine-wave：每一段是独立序列，预测同一段的逐点值；导入的单条序列逐点滑窗
    const per = data.nSeq ? Math.max(4, Math.floor(flat.length / Math.max(1, data.nSeq))) : 1;
    for (let s = 0; s + T <= flat.length; s += per) {
      seq.samples.push({
        x: flat.slice(s, s + T).map(v => [v]),
        y: tgt.slice(s, s + T).map(v => [v]),
        start: s
      });
    }
  }
  // 空回退样本按通道宽度构造（单通道任务仍得 [0]，行为不变；多通道任务避免绘制时取列得 undefined）
  if (!seq.samples.length) seq.samples.push({
    x: Array.from({ length: T }, () => Array(Math.max(1, data.inDim)).fill(0)),
    y: Array.from({ length: T }, () => Array(Math.max(1, data.outDim)).fill(0)),
    start: 0
  });
  seq.si = 0;
}

/* ================= 训练 ================= */
function oneEpoch(lr) {
  if (isSeq() && seq && seq.samples) {
    const Ss = seq.samples;
    let total = 0;
    const idx = [...Array(Ss.length).keys()];
    for (let i = Ss.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1));[idx[i], idx[j]] = [idx[j], idx[i]]; }
    for (const i of idx) {
      seq.resetState();
      seq.forwardSeq(Ss[i].x, true);
      total += seq.bptt(Ss[i].y, lr);
    }
    return total / Math.max(1, Ss.length);
  }
  if (isSeq()) return 0;
  const N = data.xs.length;
  if (!N || !net.outputs().length) return 0;
  const batchSize = +document.getElementById('tr-batch').value;
  const bs = batchSize === 0 ? N : batchSize;
  let totalLoss = 0, totalN = 0;
  const idx = [...Array(N).keys()];
  for (let i = N - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1));[idx[i], idx[j]] = [idx[j], idx[i]]; }
  const outs = net.outputs();
  const isSm = outs.length >= 2 && outs.every(o => o.act === 'softmax');
  const lossType = (data.task === 'binary' && isSm) ? 'ce' : 'mse';
  for (let b = 0; b < N; b += bs) {
    const slice = idx.slice(b, b + bs);
    net.clearAccum();
    let s = 0;
    for (const i of slice) {
      net.forward(data.xs[i]);
      s += net.accumulateGrad(data.ys[i], lossType);
    }
    net.applyAccumGrad(lr, slice.length);
    totalLoss += s; totalN += slice.length;
  }
  return totalLoss / Math.max(1, totalN);
}
async function train() {
  if (training) return;
  if (!data.xs.length) { toast('请先生成或导入数据'); return; }
  if (isSeq() && (!seq || !seq.samples || !seq.samples.length)) { toast('请先生成或导入序列数据'); return; }
  if (!isSeq() && (!net.inputs().length || !net.outputs().length)) { toast('网络为空，请先生成或补全网络'); return; }
  training = true; stopFlag = false;
  SIG.probe = null;
  const epochs = +document.getElementById('tr-epochs').value;
  const lr = +document.getElementById('tr-lr').value;
  lossHistory = [];
  setMode('run');
  const drawEvery = Math.max(1, Math.ceil(epochs / 100));
  try {
    for (let e = 0; e < epochs && !stopFlag; e++) {
      const loss = oneEpoch(lr);
      lossHistory.push(loss);
      document.getElementById('stat-epoch').textContent = `epoch ${e + 1}/${epochs}`;
      document.getElementById('stat-loss').textContent = `loss ${loss.toFixed(4)}`;
      if (e % drawEvery === 0 || e === epochs - 1) { drawLoss(); drawAll(); drawSignal(); await sleep(0); }
    }
  } catch (err) {
    console.error(err);
    toast('训练出错：' + err.message);
  } finally {
    training = false;
    drawLoss(); drawAll(); drawSignal();
  }
}
function sleep(ms) { return new Promise(r => setTimeout(r, ms || 0)); }

/* ================= 图表：误差曲线 ================= */
function minMax(arr) {
  let mn = Infinity, mx = -Infinity;
  for (const v of arr) { if (v < mn) mn = v; if (v > mx) mx = v; }
  return { mn, mx };
}
function drawLoss() {
  const W = cvLoss._w, H = cvLoss._h;
  ctxL.clearRect(0, 0, W, H);
  if (lossHistory.length < 1) return;
  const { mn, mx } = minMax(lossHistory);
  const pad = 8, rng = Math.max(1e-6, mx - mn), n = lossHistory.length;
  const stride = Math.max(1, Math.ceil(n / 600));   // 点太多时等距抽样，避免每帧 O(N²)
  const idxs = [];
  for (let i = 0; i < n; i += stride) idxs.push(i);
  if (idxs[idxs.length - 1] !== n - 1) idxs.push(n - 1);
  const xOf = i => pad + i / Math.max(1, n - 1) * (W - 2 * pad);
  const yOf = v => H - pad - (v - mn) / rng * (H - 2 * pad);
  ctxL.beginPath();
  idxs.forEach((i, k) => { const x = xOf(i), y = yOf(lossHistory[i]); k ? ctxL.lineTo(x, y) : ctxL.moveTo(x, y); });
  ctxL.strokeStyle = '#2563eb'; ctxL.lineWidth = 1.5; ctxL.stroke();
  ctxL.fillStyle = '#71717a'; ctxL.font = '10px sans-serif'; ctxL.textAlign = 'left';
  ctxL.fillText('max ' + mx.toFixed(3), pad, 12);
  ctxL.fillText('min ' + mn.toFixed(3), pad, H - 4);
}/* ================= 图表：信号与预测 ================= */
/* ---- 曲线选中：SIG 保存本帧各曲线像素坐标，供命中检测 ---- */
const SIG = { curves: [], sel: null, hover: null, probe: null, chips: [], chipHover: null, hidden: new Set(), groups: [] };
const SIG_COLORS = { pred: '#f59e0b', real: '#22c55e', raw: '#22c55e' };
const SIG_NAMES = { pred: '预测曲线', real: '真实值', raw: '原始序列' };
function sigReset() { SIG.curves.length = 0; SIG.chips.length = 0; SIG.groups.length = 0; }   // 探针保留；数据集/权重变化处显式清空 SIG.probe
function sigPrune() { if (SIG.sel && !SIG.curves.some(c => c.key === SIG.sel)) { SIG.sel = null; SIG.probe = null; } }
function sigHidden(key) { return SIG.hidden.has(key); }
/* 多变量图图例：分类 chip（可整类显隐）+ 变量 chip（逐变量显隐），返回图例区底部 y 坐标 */
function drawSigLegend(W, groups) {
  SIG.groups = groups.map(g => ({ grp: g.grp, keys: g.items.map(it => it.key) }));
  const pad = 10;
  ctxS.font = '9.5px sans-serif'; ctxS.textAlign = 'left'; ctxS.textBaseline = 'middle';
  // 第一行：分类 chip（输入/输出/模拟），按成员显隐状态呈现三态
  let catX = pad;
  for (const g of groups) {
    const keys = g.items.map(it => it.key);
    const allVis = keys.every(k => !SIG.hidden.has(k));
    const allHid = keys.every(k => SIG.hidden.has(k));
    const w = 16 + ctxS.measureText(g.name).width;
    const id = 'cat:' + g.grp;
    ctxS.fillStyle = SIG.chipHover === id ? '#e4e4e7' : '#f4f4f5';
    ctxS.beginPath(); ctxS.roundRect(catX, 4, w, 14, 3); ctxS.fill();
    if (!allVis && !allHid) {
      // 混合态：色块半透明提示部分隐藏，绘完恢复 alpha 避免影响后续曲线绘制
      ctxS.globalAlpha = 0.45;
      ctxS.fillStyle = g.color;
      ctxS.fillRect(catX + 4, 8, 6, 6);
      ctxS.globalAlpha = 1;
    } else {
      ctxS.fillStyle = allHid ? '#d4d4d8' : g.color;
      ctxS.fillRect(catX + 4, 8, 6, 6);
    }
    ctxS.fillStyle = allVis ? '#333' : '#a1a1aa';
    ctxS.fillText(g.name, catX + 12, 11);
    SIG.chips.push({ kind: 'cat', grp: g.grp, key: null, id, x: catX, y: 4, w, h: 14 });
    catX += w + 4;
  }
  // 第二行起：变量 chip，按分类顺序排列，超宽换行；全隐分类收起其变量 chip
  let vx = 10, vy = 22, drewVar = false;
  for (const g of groups) {
    const keys = g.items.map(it => it.key);
    if (keys.every(k => SIG.hidden.has(k))) continue;
    for (const it of g.items) {
      const w = 14 + ctxS.measureText(it.key).width;
      if (vx + w > W - pad && vx > pad) { vx = 10; vy += 14; }
      const hid = SIG.hidden.has(it.key);
      const id = 'var:' + it.key;
      if (SIG.chipHover === id) {
        ctxS.fillStyle = '#f4f4f5';
        ctxS.beginPath(); ctxS.roundRect(vx, vy, w, 14, 3); ctxS.fill();
      }
      ctxS.fillStyle = hid ? '#d4d4d8' : it.color;
      ctxS.fillRect(vx + 3, vy + 4, 6, 6);
      ctxS.fillStyle = hid ? '#a1a1aa' : '#333';
      ctxS.fillText(it.key, vx + 11, vy + 7);
      SIG.chips.push({ kind: 'var', grp: g.grp, key: it.key, id, x: vx, y: vy, w, h: 14 });
      vx += w + 2;
      drewVar = true;
    }
  }
  return drewVar ? vy + 14 : 4 + 14;
}
function sigChipAt(p) {
  for (const c of SIG.chips) {
    if (p.x >= c.x && p.x <= c.x + c.w && p.y >= c.y && p.y <= c.y + c.h) return c;
  }
  return null;
}
function sigApplyChip(chip) {
  if (chip.kind === 'cat') {
    const g = SIG.groups.find(g => g.grp === chip.grp);
    const keys = g ? g.keys : [];
    if (keys.length && keys.every(k => !SIG.hidden.has(k))) keys.forEach(k => SIG.hidden.add(k));
    else keys.forEach(k => SIG.hidden.delete(k));
  } else if (SIG.hidden.has(chip.key)) {
    SIG.hidden.delete(chip.key);
  } else {
    SIG.hidden.add(chip.key);
  }
  drawSignal();
}
function sigAdd(key, pts, meta) { if (pts.length >= 2) SIG.curves.push({ key, pts, meta: meta || {} }); }
function sigHit(p) {
  let best = null, bd = 8;
  for (const c of SIG.curves) {
    for (let i = 1; i < c.pts.length; i++) {
      const a = c.pts[i - 1], b = c.pts[i];
      const dx = b.x - a.x, dy = b.y - a.y, L2 = dx * dx + dy * dy;
      const t = L2 ? Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / L2)) : 0;
      const d = Math.hypot(a.x + t * dx - p.x, a.y + t * dy - p.y);
      if (d <= bd) { bd = d; best = { key: c.key, meta: c.meta, t: i - 1 + t }; }
    }
  }
  return best;
}
function sigNearestX(px) {
  // 优先当前选中曲线 → 第一条预测曲线（多变量视图）→ 旧 key 'pred'/'raw' 兜底（1→1 与单通道序列视图）
  const c = (SIG.sel && SIG.curves.find(c => c.key === SIG.sel))
    || SIG.curves.find(c => c.meta && c.meta.kind === 'pred')
    || SIG.curves.find(c => c.key === 'pred' || c.key === 'raw');
  if (!c) return null;
  let best = c.pts[0], bd = Infinity;
  for (const q of c.pts) { const d = Math.abs(q.x - px); if (d < bd) { bd = d; best = q; } }
  return best;
}
function sigStroke(key, baseW) {
  const on = SIG.sel === key, hv = SIG.hover === key;
  ctxS.lineJoin = 'round'; ctxS.lineCap = 'round';
  if (on) { ctxS.strokeStyle = 'rgba(99,102,241,.15)'; ctxS.lineWidth = baseW + 6; ctxS.stroke(); }
  ctxS.strokeStyle = SIG_COLORS[key] || '#f59e0b';
  ctxS.lineWidth = on ? baseW + 1.4 : hv ? baseW + .7 : baseW;
  ctxS.stroke();
  if (on) { ctxS.setLineDash([4, 3]); ctxS.strokeStyle = '#6366f1'; ctxS.lineWidth = 1; ctxS.stroke(); ctxS.setLineDash([]); }
}
function drawSignal() {
  sigReset();
  const W = cvSig._w, H = cvSig._h;
  ctxS.clearRect(0, 0, W, H);
  if (isSeq()) { if (seq) drawSeqSignal(); return; }
  if (!data.xs.length) return;
  if ((data.inDim || 1) > 1 || (data.outDim || 1) > 1) { drawMultiSignal(); return; }
  const pad = 10;
  // 收集范围（循环求最值，避免数据量大时展开运算符爆栈）
  const allX = data.xs.map(r => r[0]), allY = data.ys.map(r => r[0]);
  const mmX = minMax(allX), mmY = minMax(allY);
  let xmin = mmX.mn, xmax = mmX.mx;
  let ymin = mmY.mn, ymax = mmY.mx;
  const pad2 = (ymax - ymin) * 0.15 || 0.5; ymin -= pad2; ymax += pad2;
  const sx = v => pad + (v - xmin) / Math.max(1e-6, xmax - xmin) * (W - 2 * pad);
  const sy = v => H - pad - (v - ymin) / Math.max(1e-6, ymax - ymin) * (H - 2 * pad);
  // 轴
  ctxS.strokeStyle = '#e4e4e7'; ctxS.lineWidth = 1;
  ctxS.beginPath(); ctxS.moveTo(pad, sy(0)); ctxS.lineTo(W - pad, sy(0)); ctxS.stroke();
  // 散点（真实）
  ctxS.fillStyle = 'rgba(34,197,94,.7)';
  for (let i = 0; i < data.xs.length; i++) {
    ctxS.beginPath(); ctxS.arc(sx(data.xs[i][0]), sy(data.ys[i][0]), 2, 0, 7); ctxS.fill();
  }
  // 预测曲线（一维输入时）
  if (data.inDim === 1 && net.inputs().length === 1) {
    const steps = 60, pts = [];
    // 扫描前保存节点状态，扫描后恢复，避免把 xmax 处激活值留在画布上
    const saved = net.nodes.map(n => ({ v: n.v, z: n.z }));
    for (let i = 0; i <= steps; i++) {
      const x = xmin + (xmax - xmin) * i / steps;
      const y = net.forward([x])[0];
      pts.push({ x: sx(x), y: sy(y), vx: x, vy: y });
    }
    net.nodes.forEach((n, i) => { n.v = saved[i].v; n.z = saved[i].z; });
    sigAdd('pred', pts);
    ctxS.beginPath(); pts.forEach((p, i) => i ? ctxS.lineTo(p.x, p.y) : ctxS.moveTo(p.x, p.y));
    sigStroke('pred', 2);
    // 真实值曲线（按 x 排序连线，便于整体选中与对比）
    const rp = data.xs.map((r, i) => ({ x: sx(r[0]), y: sy(data.ys[i][0]), vx: r[0], vy: data.ys[i][0] }))
                      .sort((a, b) => a.vx - b.vx);
    sigAdd('real', rp);
    if (SIG.sel === 'real' || SIG.hover === 'real') {
      ctxS.beginPath(); rp.forEach((p, i) => i ? ctxS.lineTo(p.x, p.y) : ctxS.moveTo(p.x, p.y));
      sigStroke('real', 1.4);
    }
  }
  // 当前信号预测值
  const cur = data.xs[Math.floor(data.xs.length / 2)];
  if (cur) {
    const pred = net.forward(cur);
    if (!SIG.probe) {
      const s = SIG.sel ? `　｜ 已选：${SIG_NAMES[SIG.sel] || SIG.sel}（Esc 取消）` : '';
      document.getElementById('pred-info').innerHTML =
        `输入 [${cur.map(v => v.toFixed(2))}] → 预测 [${pred.map(v => v.toFixed(3))}] · 真实 [${data.ys[Math.floor(data.xs.length / 2)].map(v => v.toFixed(2))}]<span class="sig-tip">点击图框内曲线可选中</span>${s}`;
    }
  }
  sigPrune();
  drawSigProbe();
  _drawAll();     // 用当前样本的激活值刷新主画布，和 pred-info 保持一致
}

/* 多变量信号图：输入/输出维度大于 1 时，按样本编号逐变量画曲线（x 输入 / y 标签 / p 预测） */
function drawMultiSignal() {
  const W = cvSig._w, H = cvSig._h;
  if (!W || !H) return;
  const N = data.xs.length;
  if (!N) return;
  ctxS.clearRect(0, 0, W, H);
  // 逐样本前向收集预测；循环结束后网络停留在最后一个样本的激活上，
  // 结尾 _drawAll() 前补一次中间样本 forward，使主画布激活与 pred-info 一致（对齐 1→1 的保存/恢复语义）
  const preds = data.xs.map(r => net.forward(r));
  const m = Math.floor(N / 2);
  const nIn = data.inDim || 1, nOut = data.outDim || 1;
  const pad = 10, bot = 8;
  const xOf = i => pad + i / Math.max(1, N - 1) * (W - 2 * pad);
  // 色族：输入=蓝 / 标签=绿 / 预测=琥珀，各 3 色，族内按变量序号 j%3 取色
  const FAM = { in: ['#3b82f6', '#60a5fa', '#93c5fd'], label: ['#22c55e', '#4ade80', '#86efac'], pred: ['#f59e0b', '#fbbf24', '#fde68a'] };
  const LW = { in: 1.2, label: 1.8, pred: 2.2 };
  // 变量列：输入 x1..xN、标签 y1..yM、预测 p1..pM；j 为族内变量序号（用于 j%3 取色）
  const cols = [];
  for (let j = 0; j < nIn; j++) cols.push({ key: 'x' + (j + 1), kind: 'in', j, vals: data.xs.map(r => r[j]), color: FAM.in[j % 3] });
  for (let j = 0; j < nOut; j++) {
    cols.push({ key: 'y' + (j + 1), kind: 'label', j, vals: data.ys.map(r => r[j]), color: FAM.label[j % 3] });
    cols.push({ key: 'p' + (j + 1), kind: 'pred', j, vals: preds.map(r => r[j]), color: FAM.pred[j % 3] });
  }
  // 每变量独立 min-max；预测变量取值范围 = 标签列 ∪ 预测列，防止预测越界出画
  // 先写颜色注册表（含隐藏变量），sigStroke 的选中/悬停样式才能生效
  for (const c of cols) SIG_COLORS[c.key] = c.color;
  const ranges = cols.map(c => c.vals);
  for (let j = 0; j < nOut; j++) {
    const li = nIn + j * 2, pi = li + 1;
    const merged = cols[li].vals.concat(cols[pi].vals);
    ranges[li] = merged; ranges[pi] = merged;
  }
  // 上下各留 10% 边距；区间为 0 时兜底 0.5（与现有 pad2 写法一致），分母再套 1e-6 下限
  for (let k = 0; k < cols.length; k++) {
    const mm = minMax(ranges[k]);
    const mg = (mm.mx - mm.mn) * 0.1 || 0.5;
    cols[k].mn = mm.mn - mg;
    cols[k].span = Math.max(1e-6, (mm.mx + mg) - cols[k].mn);
  }
  // 图例分组：输入/输出/模拟，各含对应变量 key 与颜色
  const groups = [
    { grp: 'in', name: '输入', color: FAM.in[0], kind: 'in' },
    { grp: 'label', name: '输出', color: FAM.label[0], kind: 'label' },
    { grp: 'pred', name: '模拟', color: FAM.pred[0], kind: 'pred' }
  ].map(g => ({
    grp: g.grp, name: g.name, color: g.color,
    items: cols.filter(c => c.kind === g.kind).map(c => ({ key: c.key, color: c.color }))
  }));
  const legendBottom = drawSigLegend(W, groups);
  const top = legendBottom + 3;
  const yOf = (c, v) => top + (1 - (v - c.mn) / c.span) * (H - top - bot);
  for (const c of cols) {
    if (sigHidden(c.key)) continue;
    const color = c.color;
    const pts = c.vals.map((v, i) => ({ x: xOf(i), y: yOf(c, v), i, vx: i, vy: v }));
    if (pts.length < 2) continue;   // 单样本等情形：sigAdd 不注册，避免命中检测误判
    ctxS.beginPath();
    pts.forEach((p, i) => i ? ctxS.lineTo(p.x, p.y) : ctxS.moveTo(p.x, p.y));
    sigAdd(c.key, pts, { kind: c.kind, name: c.key });
    sigStroke(c.key, LW[c.kind]);
    ctxS.fillStyle = color;   // 小圆点 r=2
    for (const p of pts) { ctxS.beginPath(); ctxS.arc(p.x, p.y, 2, 0, 7); ctxS.fill(); }
  }
  // 信息栏：仅无探针时写中间样本各变量原始值；尾部沿用 1→1 版的提示与已选后缀
  if (!SIG.probe) {
    const seg = (name, arr, f) => arr.map((v, i) => `${name}${i + 1}=${f(v)}`).join(', ');
    const s = SIG.sel ? `　｜ 已选：${SIG_NAMES[SIG.sel] || SIG.sel}（Esc 取消）` : '';
    document.getElementById('pred-info').innerHTML =
      `输入 [${seg('x', data.xs[m], v => v.toFixed(2))}] ｜ 真实 [${seg('y', data.ys[m] || [], v => v.toFixed(2))}] ｜ 模拟 [${seg('p', preds[m] || [], v => v.toFixed(3))}]` +
      `<span class="sig-tip">点击图框内曲线可选中</span>${s}`;
  }
  net.forward(data.xs[m]);   // 主画布激活对齐 pred-info 的中间样本
  sigPrune();
  drawSigProbe();
  _drawAll();
}

/* 序列模式的信号图：显示当前序列窗口的真实值与预测（与原始序列同一时间轴） */
function drawSeqSignal() {
  const W = cvSig._w, H = cvSig._h;
  ctxS.clearRect(0, 0, W, H);
  const sm = seq.samples && seq.samples[seq.si || 0];
  if (!sm) { ctxS.fillStyle = '#a1a1aa'; ctxS.font = '10px sans-serif'; ctxS.fillText('数据太短，请增加样本数或减小时间步', 10, H / 2); return; }
  if ((data.inDim || 1) > 1 || (data.outDim || 1) > 1) { drawSeqMulti(sm); return; }
  const T = sm.x.length;
  const series = (seq.targetSeries && seq.targetSeries.length) ? seq.targetSeries : (seq.series || []);
  const N = Math.max(1, series.length - 1);
  const sxIdx = i => 10 + Math.max(0, Math.min(N, i)) / N * (W - 20);
  // 前向当前窗口（存缓存供主画布显示激活/门控）
  seq.resetState();
  const pred = seq.forwardSeq(sm.x, true);
  const mmY = minMax(series.concat(sm.y.map(r => r[0]), pred.map(r => r[0])));
  let ymin = mmY.mn, ymax = mmY.mx;
  const p2 = (ymax - ymin) * 0.15 || 0.5; ymin -= p2; ymax += p2;
  const sy = v => H - 8 - (v - ymin) / Math.max(1e-6, ymax - ymin) * (H - 16);
  const start = sm.start || 0;
  // 目标序列（next: x_t → x_{t+1}，预测值对齐 t+1；sine: 对齐同一时刻）
  const tgtIdx = i => seq.task === 'next' ? start + 1 + i : start + i;
  // 高亮当前窗口
  const winLo = sxIdx(start), winHi = sxIdx(Math.max(start + T - 1, tgtIdx(T - 1)));
  ctxS.fillStyle = 'rgba(99,102,241,.08)';
  ctxS.fillRect(Math.min(winLo, winHi), 4, Math.max(2, Math.abs(winHi - winLo)), H - 8);
  ctxS.strokeStyle = '#e4e4e7'; ctxS.lineWidth = 1;
  ctxS.beginPath(); ctxS.moveTo(10, sy(0)); ctxS.lineTo(W - 10, sy(0)); ctxS.stroke();
  if (series.length > 1) {
    const rpts = series.map((v, i) => ({ x: sxIdx(i), y: sy(v), i, vx: i, vy: v }));
    sigAdd('raw', rpts);
    ctxS.beginPath(); rpts.forEach((p, i) => i ? ctxS.lineTo(p.x, p.y) : ctxS.moveTo(p.x, p.y));
    if (SIG.sel === 'raw' || SIG.hover === 'raw') sigStroke('raw', 1);
    else { ctxS.strokeStyle = 'rgba(34,197,94,.3)'; ctxS.lineWidth = 1; ctxS.stroke(); }
  }
  const ppts = pred.map((y, i) => { const idx = tgtIdx(i); return { x: sxIdx(idx), y: sy(y[0]), i: idx, vx: idx, vy: y[0] }; });
  sigAdd('pred', ppts);
  ctxS.beginPath(); ppts.forEach((p, i) => i ? ctxS.lineTo(p.x, p.y) : ctxS.moveTo(p.x, p.y));
  sigStroke('pred', 2);
  ctxS.fillStyle = 'rgba(34,197,94,.9)';
  sm.y.forEach((y, i) => { ctxS.beginPath(); ctxS.arc(sxIdx(tgtIdx(i)), sy(y[0]), 2, 0, 7); ctxS.fill(); });
  const last = T - 1;
  if (!SIG.probe) {
    const s = SIG.sel ? `　｜ 已选：${SIG_NAMES[SIG.sel] || SIG.sel}（Esc 取消）` : '';
    document.getElementById('pred-info').innerHTML =
      `窗口#${(seq.si || 0) + 1}/${seq.samples.length} · 预测 x${sub(last + 1)}=${pred[last][0].toFixed(3)} · 真实=${sm.y[last][0].toFixed(3)}<span class="sig-tip">点击图框内曲线可选中</span>${s}`;
  }
  sigPrune();
  drawSigProbe();
  _drawAll();
}

/* 多通道序列信号图：多维序列任务下输入通道 x1..xN（蓝系）、标签 y1..yM（绿系散点）、预测 p1..pM（琥珀系），接入图例显隐，每通道独立归一化 */
function drawSeqMulti(sm) {
  const W = cvSig._w, H = cvSig._h;
  const T = sm.x.length;
  const series = seq.series || [];                 // multiseq 下为二维行
  // 前向当前窗口（存缓存供主画布显示激活/门控）
  seq.resetState();
  const pred = seq.forwardSeq(sm.x, true);
  const nIn = data.inDim || 1, nOut = data.outDim || 1;
  const N = Math.max(1, series.length - 1);
  const sxIdx = i => 10 + Math.max(0, Math.min(N, i)) / N * (W - 20);
  const start = sm.start || 0;
  // multiseq 逐点对齐（同一 t），窗口高亮公式与单通道版一致
  const tgtIdx = i => start + i;
  // 每通道独立 min-max + 10% 边距 + 1e-6/||0.5 双重保护（同 drawMultiSignal）
  const mkScale = vals => {
    const mm = minMax(vals);
    const mg = (mm.mx - mm.mn) * 0.1 || 0.5;
    const mn = mm.mn - mg;
    return { mn, span: Math.max(1e-6, (mm.mx + mg) - mn) };
  };
  // 色族：输入=蓝 / 标签=绿 / 预测=琥珀，各 3 色，族内按通道序号 %3 取色（与多变量图一致）
  const IN_COLORS = ['#3b82f6', '#60a5fa', '#93c5fd'];
  const LABEL_COLORS = ['#22c55e', '#4ade80', '#86efac'];
  const PRED_COLORS = ['#f59e0b', '#fbbf24', '#fde68a'];
  // 预写颜色注册表（含隐藏通道），保证显隐切换后选中/悬停样式一致
  for (let k = 0; k < nIn; k++) SIG_COLORS['x' + (k + 1)] = IN_COLORS[k % 3];
  for (let m = 0; m < nOut; m++) SIG_COLORS['p' + (m + 1)] = PRED_COLORS[m % 3];
  // 图例分组：输入/输出/模拟；标签 y* 仅用于图例与显隐，不注册曲线
  const legendGroups = [
    { grp: 'in', name: '输入', color: IN_COLORS[0], kind: 'x' },
    { grp: 'label', name: '输出', color: LABEL_COLORS[0], kind: 'y' },
    { grp: 'pred', name: '模拟', color: PRED_COLORS[0], kind: 'p' }
  ].map(g => {
    const cnt = g.kind === 'x' ? nIn : nOut;
    const pal = g.kind === 'x' ? IN_COLORS : g.kind === 'y' ? LABEL_COLORS : PRED_COLORS;
    return {
      grp: g.grp, name: g.name, color: g.color,
      items: Array.from({ length: cnt }, (_, j) => ({ key: g.kind + (j + 1), color: pal[j % 3] }))
    };
  });
  const legendBottom = drawSigLegend(W, legendGroups);
  const top = legendBottom + 3;
  const yOf = (c, v) => H - 8 - (v - c.mn) / c.span * (H - top - 8);
  // 高亮当前窗口（绘图区在图例下方）
  const winLo = sxIdx(start), winHi = sxIdx(Math.max(start + T - 1, tgtIdx(T - 1)));
  ctxS.fillStyle = 'rgba(99,102,241,.08)';
  ctxS.fillRect(Math.min(winLo, winHi), top, Math.max(2, Math.abs(winHi - winLo)), H - top - 8);
  // 输入通道：蓝系细线（1px）画整条序列列；未选中时淡蓝
  if (series.length > 1) {
    for (let k = 0; k < nIn; k++) {
      const key = 'x' + (k + 1);
      if (sigHidden(key)) continue;
      const sc = mkScale(series.map(r => r[k]));
      const pts = series.map((r, i) => ({ x: sxIdx(i), y: yOf(sc, r[k]), i, vx: i, vy: r[k] }));
      ctxS.beginPath(); pts.forEach((p, i) => i ? ctxS.lineTo(p.x, p.y) : ctxS.moveTo(p.x, p.y));
      sigAdd(key, pts, { kind: 'in' });
      if (SIG.sel === key || SIG.hover === key) sigStroke(key, 1);
      else { ctxS.strokeStyle = 'rgba(59,130,246,.3)'; ctxS.lineWidth = 1; ctxS.stroke(); }
    }
  }
  // 输出通道：预测琥珀线（2px）+ 标签绿散点（不 sigAdd）；范围 = 标签列 ∪ 预测列，防止预测越界出画
  // 范围始终按 标签∪预测 计算，不随显隐变化
  for (let m = 0; m < nOut; m++) {
    const yKey = 'y' + (m + 1);
    const pKey = 'p' + (m + 1);
    const sc = mkScale(sm.y.map(r => r[m]).concat(pred.map(r => r[m])));
    if (!sigHidden(pKey)) {
      const ppts = pred.map((r, i) => { const idx = tgtIdx(i); return { x: sxIdx(idx), y: yOf(sc, r[m]), i: idx, vx: idx, vy: r[m] }; });
      ctxS.beginPath(); ppts.forEach((p, i) => i ? ctxS.lineTo(p.x, p.y) : ctxS.moveTo(p.x, p.y));
      sigAdd(pKey, ppts, { kind: 'pred' });
      sigStroke(pKey, 2);
    }
    if (!sigHidden(yKey)) {
      ctxS.fillStyle = 'rgba(34,197,94,.9)';
      sm.y.forEach((r, i) => { ctxS.beginPath(); ctxS.arc(sxIdx(tgtIdx(i)), yOf(sc, r[m]), 2, 0, 7); ctxS.fill(); });
    }
  }
  // 信息栏：仅无探针时写；逐输出通道显示 预测/目标；尾部沿用单通道版的提示与已选后缀
  const last = T - 1;
  if (!SIG.probe) {
    const s = SIG.sel ? `　｜ 已选：${SIG_NAMES[SIG.sel] || SIG.sel}（Esc 取消）` : '';
    const segs = [];
    for (let m = 0; m < nOut; m++) segs.push(`y${m + 1} 预测=${pred[last][m].toFixed(3)}/目标=${sm.y[last][m].toFixed(3)}`);
    document.getElementById('pred-info').innerHTML =
      `窗口#${(seq.si || 0) + 1}/${seq.samples.length} · ${segs.join(' · ')}<span class="sig-tip">点击图框内曲线可选中</span>${s}`;
  }
  sigPrune();
  drawSigProbe();
  _drawAll();
}
/* 探针：选中曲线后在鼠标处画竖线与数值 */
function drawSigProbe() {
  const pr = SIG.probe; if (!pr) return;
  const H = cvSig._h;
  ctxS.save();
  ctxS.setLineDash([3, 3]); ctxS.strokeStyle = '#6366f1'; ctxS.lineWidth = 1;
  ctxS.beginPath(); ctxS.moveTo(pr.x, 8); ctxS.lineTo(pr.x, H - 8); ctxS.stroke();
  ctxS.restore();
  ctxS.fillStyle = '#6366f1';
  ctxS.beginPath(); ctxS.arc(pr.x, pr.y, 3, 0, 7); ctxS.fill();
  ctxS.strokeStyle = '#fff'; ctxS.lineWidth = 1.5; ctxS.stroke();
  const txt = `${SIG_NAMES[pr.key] || pr.key}  ${pr.vy.toFixed(3)}`;
  ctxS.font = '9.5px ui-monospace, monospace';
  const w = ctxS.measureText(txt).width + 8;
  let bx = pr.x + 8; if (bx + w > cvSig._w - 4) bx = pr.x - 8 - w;
  ctxS.fillStyle = 'rgba(24,24,27,.9)';
  ctxS.beginPath(); ctxS.roundRect(bx, Math.max(4, pr.y - 16), w, 14, 3); ctxS.fill();
  ctxS.fillStyle = '#f4f4f5'; ctxS.fillText(txt, bx + 4, Math.max(4, pr.y - 16) + 9.5);
}
/* 由命中点计算探针数值 */
function sigProbeAt(hit, px) {
  const c = SIG.curves.find(c => c.key === hit.key); if (!c) return null;
  const i = Math.round(hit.t), q = c.pts[Math.max(0, Math.min(c.pts.length - 1, i))];
  return { key: hit.key, x: px, y: q.y, vx: q.vx, vy: q.vy, idx: q.i };
}
function seqStepFwd() { if (seq && seq.samples && seq.samples.length) { seq.si = ((seq.si || 0) + 1) % seq.samples.length; SIG.probe = null; drawSignal(); drawAll(); } }

/* ---- 信号图交互：悬停高亮 / 点击选中 / 选中后拖动查看数值 ---- */
function sigPos(ev) {
  const r = cvSig.getBoundingClientRect();
  const x = (ev.clientX - r.left) * (cvSig._w / r.width), y = (ev.clientY - r.top) * (cvSig._h / r.height);
  return { x, y };
}
let sigDrag = false;
cvSig.addEventListener('mousemove', ev => {
  const p = sigPos(ev);
  if (sigDrag && SIG.sel) {
    const q = sigNearestX(p.x);
    if (q) {
      const c = SIG.curves.find(c => c.key === SIG.sel);
      const best = c ? c.pts.reduce((a, b) => Math.abs(b.x - q.x) < Math.abs(a.x - q.x) ? b : a) : q;
      SIG.probe = { key: SIG.sel, x: best.x, y: best.y, vx: best.vx, vy: best.vy, idx: best.i };
      const info = document.getElementById('pred-info');
      info.innerHTML = SIG.probe.key === 'pred'
        ? `选中：<b>预测曲线</b> · x=${best.vx.toFixed(3)} → y=${best.vy.toFixed(3)}`
        : `选中：<b>${SIG_NAMES[SIG.probe.key] || SIG.probe.key}</b> · x=${best.vx.toFixed(3)} → y=${best.vy.toFixed(3)}`;
      drawSignal();
    }
    return;
  }
  const ch = sigChipAt(p);
  if (ch) {
    cvSig.style.cursor = 'pointer';
    const changed = SIG.chipHover !== ch.id || !!SIG.hover;
    SIG.chipHover = ch.id; SIG.hover = null;
    if (changed) drawSignal();
    return;
  }
  if (SIG.chipHover) { SIG.chipHover = null; drawSignal(); }
  const h = sigHit(p);
  const k = h ? h.key : null;
  cvSig.style.cursor = k ? 'pointer' : 'default';
  if (k !== SIG.hover) { SIG.hover = k; drawSignal(); }
});
cvSig.addEventListener('mouseleave', () => {
  if (SIG.hover || SIG.chipHover) { SIG.hover = null; SIG.chipHover = null; drawSignal(); }
  sigDrag = false;
});
cvSig.addEventListener('mousedown', ev => {
  const p = sigPos(ev);
  const ch = sigChipAt(p);
  if (ch) { sigDrag = false; sigApplyChip(ch); return; }
  const h = sigHit(p);
  SIG.sel = h ? h.key : null;
  sigDrag = !!SIG.sel;
  SIG.probe = SIG.sel ? sigProbeAt(h, p.x) : null;
  drawSignal();
});
window.addEventListener('mouseup', () => { sigDrag = false; });
cvSig.addEventListener('dblclick', ev => {
  if (sigChipAt(sigPos(ev))) { ev.preventDefault(); return; }
  SIG.sel = null; SIG.probe = null; drawSignal(); ev.preventDefault();
});
document.addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT' || ev.target.tagName === 'TEXTAREA') return;
  if (ev.key === 'Escape' && (SIG.sel || SIG.probe)) { SIG.sel = null; SIG.probe = null; drawSignal(); }
});

/* ================= 模式 / 工具 ================= */
function setMode(m) {
  mode = m;
  document.getElementById('btn-mode-edit').classList.toggle('active', m === 'edit');
  document.getElementById('btn-mode-run').classList.toggle('active', m === 'run');
  document.getElementById('canvas-hint').style.display = (m === 'edit' && !isSeq()) ? 'block' : 'none';
  if (m === 'run') {
    if (isSeq() && seq) { if (seq.samples && seq.samples.length) { seq.resetState(); seq.forwardSeq(seq.samples[seq.si || 0].x, true); } }
    else if (data.xs.length) net.forward(data.xs[0]);
  }
  drawAll();
}
const TYPE_HINT = {
  mlp: '前馈网络：信号单向逐层传播，适合静态映射。',
  rnn: '循环网络：隐状态跨时间传递，适合序列数据。可切"序列预测"任务。',
  lstm: 'LSTM：输入门/遗忘门/输出门 + 记忆单元，缓解长程梯度消失。',
  gru: 'GRU：更新门 z + 重置门 r，结构更轻，效果常与 LSTM 相当。'
};
let mlpHidden = '4,3', seqHidden = '4';
function setNetType(t) {
  if (t === netType) return;
  const wasSeq = isSeq();
  netType = t;
  document.querySelectorAll('.typebtn').forEach(b => b.classList.toggle('active', b.dataset.type === t));
  document.getElementById('type-hint').textContent = TYPE_HINT[t];
  const s = isSeq();
  document.getElementById('row-hidden').querySelector('label').textContent = s ? '循环单元数' : '隐藏层配置';
  document.getElementById('row-act').style.display = s ? 'none' : 'flex';
  document.getElementById('row-outact').style.display = s ? 'none' : 'flex';
  document.getElementById('row-seq').style.display = s ? 'flex' : 'none';
  document.getElementById('row-batch').style.display = s ? 'none' : 'flex';
  document.getElementById('seq-hint').style.display = s ? 'block' : 'none';
  document.getElementById('canvas-hint').style.display = (mode === 'edit' && !s) ? 'block' : 'none';
  document.getElementById('btn-seq-next').style.display = s ? '' : 'none';
  // 前馈隐藏层配置（如 4,3）和序列循环单元数分开保存，互不覆盖
  if (s !== wasSeq) {
    const hin = document.getElementById('arch-hidden');
    if (s) { mlpHidden = hin.value; hin.value = seqHidden; }
    else { seqHidden = hin.value; hin.value = mlpHidden; }
  }
  const task = document.getElementById('data-task');
  if (s !== wasSeq) {
    if (s) {
      if (!SEQ_TASKS.includes(task.value)) { task.dataset.prev = task.value; task.value = 'sine'; }
    } else if (SEQ_TASKS.includes(task.value)) {
      task.value = task.dataset.prev || 'regression';
    }
  }
  syncDataControls();
  lossHistory = [];
  if (s && wasSeq) {
    buildNetwork();                       // 保留已导入/生成的数据，仅切换循环单元类型
  } else {
    seq = s ? new SeqNet(t) : null;
    net = s ? seq : new Net();
    genData();                            // 按新类型生成匹配数据；空网络自动按数据维度建网并布局
  }
  if (ED.card || ED.ctx) edCloseAll(true);
  drawLoss(); drawAll(); drawSignal();
}
function toast(msg) {
  const t = document.createElement('div');
  t.textContent = msg;
  t.style.cssText = 'position:fixed;bottom:60px;left:50%;transform:translateX(-50%);background:rgba(0,0,0,.8);color:#fff;padding:8px 16px;border-radius:20px;font-size:12px;z-index:99';
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 2200);
}

/* ================= 事件绑定 ================= */
document.getElementById('btn-mode-edit').onclick = () => setMode('edit');
document.getElementById('btn-mode-run').onclick = () => setMode('run');
document.getElementById('btn-auto').onclick = () => {
  if (isSeq()) { toast('序列模型由参数决定结构，无需自动布局'); return; }
  autoLayout(); drawAll();
};
document.getElementById('btn-clear').onclick = () => {
  if (isSeq()) { toast('序列模型由参数决定结构，无法手动清空'); return; }
  net.nodes = []; net.edges = []; net._id = 1;
  if (ED.card || ED.ctx) edCloseAll(true); else drawAll();
};
document.getElementById('btn-example').onclick = () => {
  if (isSeq()) { toast('示例网络仅适用于前馈模型'); return; }
  document.getElementById('arch-hidden').value = '4,3';
  document.getElementById('arch-act').value = 'tanh';
  document.getElementById('arch-outact').value = 'linear';
  buildNetwork(); toast('已生成示例网络 1→4→3→1');
};
document.getElementById('btn-build').onclick = buildNetwork;
document.getElementById('btn-gen').onclick = genData;
document.getElementById('btn-seq-next').onclick = seqStepFwd;
document.getElementById('data-task').onchange = () => { syncDataControls(); genData(); };
document.getElementById('btn-import').onclick = () => document.getElementById('file-input').click();
document.getElementById('file-input').onchange = e => {
  const f = e.target.files[0]; if (!f) return;
  const r = new FileReader();
  r.onload = () => parseCSV(r.result);
  r.readAsText(f);
};
document.getElementById('btn-train').onclick = train;
document.getElementById('btn-step').onclick = () => {
  if (!data.xs.length) { toast('请先生成数据'); return; }
  setMode('run');
  SIG.probe = null;
  const loss = oneEpoch(+document.getElementById('tr-lr').value);
  lossHistory.push(loss);
  document.getElementById('stat-epoch').textContent = `epoch ${lossHistory.length}`;
  document.getElementById('stat-loss').textContent = `loss ${loss.toFixed(4)}`;
  drawLoss(); drawAll(); drawSignal();
};
document.getElementById('btn-reset').onclick = () => {
  SIG.probe = null;
  if (isSeq() && seq) { seq.resetWeights(); if (seq.samples && seq.samples.length) { seq.resetState(); seq.forwardSeq(seq.samples[seq.si || 0].x, true); } }
  else net.resetWeights();
  lossHistory = []; drawLoss(); drawAll(); drawSignal();
};
document.getElementById('btn-stop').onclick = () => { stopFlag = true; };
document.querySelectorAll('.typebtn').forEach(b => b.onclick = () => setNetType(b.dataset.type));
document.getElementById('seq-T').onchange = () => { if (isSeq()) buildNetwork(); };

/* ================= 初始化 ================= */
setTimeout(() => {
  fitAll();
  syncDataControls();
  buildNetwork();     // 先按默认 1→1 建网
  genData();          // 再生成数据；维度一致不会重建/弹提示
}, 50);