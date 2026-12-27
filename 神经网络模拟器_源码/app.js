/* ================= 全局状态 ================= */
const net = new Net();             // MLP 实例
let seq = null;                    // 序列模型实例（RNN/LSTM/GRU）
let netType = 'mlp';               // mlp | rnn | lstm | gru
let mode = 'edit';                 // edit | run
let layout = {};                   // 自动布局坐标缓存
const S = {
  dragging: null, linking: null, hover: null,
  offset: { x: 0, y: 0 }, scale: 1,
};
let data = { xs: [], ys: [], inDim: 1, outDim: 1, task: 'regression' };
let lossHistory = [];
let training = false, stopFlag = false;
const isSeq = () => netType !== 'mlp';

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
window.addEventListener('resize', fitAll);

/* ================= 自动布局 ================= */
function autoLayout() {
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
      ctx.font = (selE ? 'bold ' : '') + '10px sans-serif';
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      const lx = (a.x + b.x) / 2, ly = (a.y + b.y) / 2 - 6;
      ctx.fillText(e.w.toFixed(2) + (e.lockW ? '🔒' : ''), lx, ly);
    }
  }
  // 正在拉线
  if (S.linking) {
    const a = net.getNode(S.linking.from);
    ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(S.linking.mx, S.linking.my);
    ctx.strokeStyle = '#94a3b8'; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]); ctx.stroke(); ctx.setLineDash([]);
  }
  // 节点
  const R = 18;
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
    ctx.font = '11px sans-serif';
    ctx.fillText(mode === 'run' ? n.v.toFixed(2) : (n.label || n.type[0].toUpperCase()).slice(0, 4), n.x, n.y);
    // 偏置 + 激活函数名（锁定→琥珀色，选中→靛蓝加粗）
    const selN = ED.card && ED.card.kind === 'node' && ED.card.id === n.id;
    if (selN) { ctx.beginPath(); ctx.arc(n.x, n.y, R + 5, 0, 7); ctx.strokeStyle = 'rgba(99,102,241,.6)'; ctx.lineWidth = 1.5; ctx.setLineDash([3, 3]); ctx.stroke(); ctx.setLineDash([]); }
    ctx.fillStyle = n.lockBias ? '#f59e0b' : (selN ? '#4f46e5' : '#71717a');
    ctx.font = (selN ? 'bold ' : '') + '9px sans-serif';
    ctx.fillText(`b=${n.bias.toFixed(2)}${n.lockBias ? '🔒' : ''}`, n.x, n.y + R + 8);
    if (n.type !== 'in') ctx.fillText(n.act + (n.locked ? '🔒' : ''), n.x, n.y - R - 7);
    if (n.label) { ctx.fillStyle = '#4f46e5'; ctx.fillText(n.label, n.x, n.y - R - 17); }
  }
}

/* ================= 序列模型渲染（时间展开） ================= */
// 布局缓存：每个时间步的单元坐标，供交互/高亮使用
let seqLayout = { cells: [], x: {}, y: {}, R: 16 };

function drawSeq() {
  if (!seq) return;
  const W = cv._w, H = cv._h;
  const T = seq.T, Hh = seq.H;
  const padL = 60, padR = 60, padT = 46, padB = 40;
  const cols = T;                                   // 时间步列
  const colGap = (W - padL - padR) / Math.max(1, cols - 1);
  const cellR = Math.max(9, Math.min(20, (H - padT - padB) / (Hh + 2) * 0.42));
  const cy = H / 2;
  seqLayout.R = cellR; seqLayout.cells = []; seqLayout.x = {}; seqLayout.y = {};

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
  // 循环自环箭头（第一个单元下方，表示 RNN 的"循环"本质）
  const loopX = padL + cellR * 0.2, loopY = cy + cellR * 1.2;
  ctx.beginPath();
  ctx.arc(loopX, loopY, 9, Math.PI * 0.2, Math.PI * 1.8, true);
  ctx.strokeStyle = 'rgba(99,102,241,.5)'; ctx.lineWidth = 1.3; ctx.stroke();
  ctx.fillStyle = 'rgba(99,102,241,.7)'; ctx.font = '8px sans-serif'; ctx.textAlign = 'center';
  ctx.fillText('循环', loopX, loopY + 16);

  // —— 每个时间步单元 ——
  for (let t = 0; t < T; t++) {
    const cx = padL + t * colGap;
    // 输入 x_t
    const ix = cx, iy = padT - 14;
    ctx.beginPath(); ctx.arc(ix, iy, 8, 0, 7);
    ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = '#22c55e'; ctx.stroke();
    ctx.fillStyle = '#166534'; ctx.font = '9px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('x' + sub(t), ix, iy);
    // x → 单元 连线
    ctx.beginPath(); ctx.moveTo(ix, iy + 8); ctx.lineTo(cx, cy - cellR);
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
        ctx.lineWidth = (S.hover === key) ? 2.5 : 1.6; ctx.strokeStyle = '#6366f1'; ctx.stroke();
        if (mode === 'run') fillAct(cx, yy, cellR - 2, actV);
        ctx.fillStyle = '#3730a3'; ctx.font = '9px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.fillText(mode === 'run' ? actV.toFixed(2) : 'h', cx, yy);
      } else {
        // 门控单元：一行 4(LSTM)/3(GRU) 个门小方块 + 状态圆
        drawGatedCell(cx, yy, cellR, t, j, actV, gates, gCol, gName);
      }
    }
    // 输出 y_t
    const ox = cx, oy = H - padB + 12;
    ctx.beginPath(); ctx.arc(ox, oy, 8, 0, 7);
    ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = 1.5; ctx.strokeStyle = '#f59e0b'; ctx.stroke();
    ctx.fillStyle = '#b45309'; ctx.font = '9px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText('y' + sub(t), ox, oy);
    ctx.beginPath(); ctx.moveTo(cx, cy + cellR); ctx.lineTo(ox, oy - 8);
    ctx.strokeStyle = 'rgba(245,158,11,.4)'; ctx.lineWidth = 1; ctx.stroke();
    // 时间步标签
    ctx.fillStyle = '#a1a1aa'; ctx.font = '9px sans-serif'; ctx.textAlign = 'center';
    ctx.fillText('t=' + t, cx, padT - 26);
  }
  // 图例（右上）
  ctx.fillStyle = '#71717a'; ctx.font = '9px sans-serif'; ctx.textAlign = 'left';
  const kindLabel = { rnn: 'RNN 循环网络', lstm: 'LSTM 长短期记忆', gru: 'GRU 门控循环' }[seq.kind];
  ctx.fillText(kindLabel + ` · ${seq.inDim}→${Hh}→${seq.outDim} · 展开${T}步`, padL, 16);
}
function cellY(j, Hh, cy, R) {
  if (Hh === 1) return cy;
  const span = Math.min(38, R * 2.4);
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
  const gw = 7, gh = 9, gg = 2;
  const totalW = gates.length * (gw + gg) - gg;
  let gx = cx - totalW / 2;
  const gy = yy - gh / 2;
  const cache = seq.cache && seq.cache.gates[t];
  for (const g of gates) {
    let val = 0;
    if (cache) { const arr = cache[g]; if (arr) val = arr[j]; }
    ctx.fillStyle = gCol[g];
    ctx.globalAlpha = Math.min(1, Math.abs(val) * 0.7 + 0.25);
    ctx.fillRect(gx, gy, gw, gh);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = 'rgba(255,255,255,.7)'; ctx.lineWidth = 0.5; ctx.strokeRect(gx, gy, gw, gh);
    ctx.fillStyle = '#fff'; ctx.font = '6px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(gName[g], gx + gw / 2, gy + gh / 2);
    gx += gw + gg;
  }
  // 状态圆在下方
  ctx.beginPath(); ctx.arc(cx, yy + R * 0.62, R * 0.4, 0, 7);
  ctx.fillStyle = '#fff'; ctx.fill(); ctx.lineWidth = 1.2; ctx.strokeStyle = '#6366f1'; ctx.stroke();
  if (mode === 'run') fillAct(cx, yy + R * 0.62, R * 0.4 - 1, actV);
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
    const P = edgePts(e);
    let prev = P[0];
    for (let i = 1; i <= 24; i++) {                 // 沿曲线采样，比三段折线准
      const cur = bez(P[0], P[1], P[2], P[3], i / 24);
      const d = ptSeg(p.x, p.y, prev.x, prev.y, cur.x, cur.y);
      if (d < bd) { bd = d; best = e; }
      prev = cur;
    }
  }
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
      if (n.locked) { edOpenNode(n, p.x, p.y); return; }
      S.dragging = n.id; S.dragMoved = false; S.downAt = { x: p.x, y: p.y };
      edOpenNode(n, p.x, p.y);
    } else {
      const e = hitEdge(p);
      if (e) { edOpenEdge(e, p.x, p.y); S.dragging = null; return; }
      edCloseAll(true);
      S.linking = { from: null, mx: p.x, my: p.y };
      const nn = hitNode(p); if (nn) S.linking.from = nn.id;
    }
  } else { if (n) S.dragging = n.id; }
});
cv.addEventListener('mousemove', ev => {
  const p = getXY(ev);
  if (isSeq()) {
    let hk = null;
    for (const c of (seqLayout.cells || [])) if (Math.hypot(c.x - p.x, c.y - p.y) < c.r + 3) { hk = c.t + '-' + c.j; break; }
    S.hover = hk;
    if (hk) { const [t, j] = hk.split('-').map(Number);
      const cell = seq.cache && seq.cache.hs && seq.cache.hs[t + 1];
      const g = seq.cache && seq.cache.gates && seq.cache.gates[t];
      let txt = `<b>${({ rnn: 'RNN', lstm: 'LSTM', gru: 'GRU' })[seq.kind]} 单元</b>　时间步 t=${t} · 第 ${j + 1} 个隐单元\\n激活 h=${cell ? cell[j].toFixed(4) : '—'}`;
      if (g) { const nm = { i: '输入门', f: '遗忘门', g: '候选状态', o: '输出门', z: '更新门', r: '重置门', h: '候选' };
        txt += '\n' + Object.keys(g).map(k => `${nm[k] || k}=${g[k][j].toFixed(3)}`).join('　'); }
      showTip(txt, p.x, p.y);
    } else hideTip();
    drawAll(); return;
  }
  const hn = hitNode(p); const he = hn ? null : hitEdge(p);
  S.selEdge = he ? he.id : (ED.card && ED.card.kind === 'edge' ? ED.card.id : null);
  S.hover = hn ? hn.id : (he ? 'e' + he.id : null);
  S.selEdge = he ? he.id : (ED.card && ED.card.kind === 'edge' ? ED.card.id : null);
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
    if (n && n.id !== S.linking.from) net.connect(S.linking.from, n.id);
    S.linking = null;
  }
  if (S.dragging != null && !S.dragMoved && ED.card && ED.card.kind === 'node') { /* 单击已开卡 */ }
  S.dragging = null; S.dragMoved = false; drawAll();
});
cv.addEventListener('contextmenu', ev => {
  ev.preventDefault();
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
  if (mode !== 'edit') return;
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
  if (!el) { el = document.createElement('div'); el.innerHTML = card.html; el = el.firstChild; box.appendChild(el); }
  else el.outerHTML = card.html;
  el = box.querySelector('.ed-card');
  const r = cv.getBoundingClientRect();
  const W = el.offsetWidth || 190, Hh = el.offsetHeight || 150;
  let x = Math.min(Math.max(6, card.x), r.width - W - 6), y = Math.min(Math.max(6, card.y), r.height - Hh - 6);
  el.style.left = x + 'px'; el.style.top = y + 'px';
  el.addEventListener('mousedown', e => e.stopPropagation());
  el.onclick = ev => {
    const t = ev.target.closest('[data-act]'); if (!t) return;
    const a = t.dataset.act;
    if (a === 'close') { edCloseAll(); return; }
    if (t.tagName === 'INPUT' && t.type === 'checkbox') { edApply(card, a, t.checked); return; }
    if (t.tagName === 'BUTTON' || t.classList.contains('ed-wb')) { edApply(card, a); return; }
  };
  el.onchange = ev => { const t = ev.target.closest('[data-act]'); if (t && t.tagName !== 'BUTTON') edApply(card, t.dataset.act, t.value); };
  el.oninput = ev => { const t = ev.target.closest('[data-act="wrange"]');
    if (t) { const c = card.kind === 'edge' && net.edges.find(x => x.id === card.id); if (c) { c.w = +t.value; drawAll(); }
             const num = el.querySelector('input[data-act="w"]'); if (num) num.value = (+t.value).toFixed(2); } };
  el.onkeydown = ev => { if (ev.key === 'Enter') ev.target.blur(); if (ev.key === 'Escape') edCloseAll(); ev.stopPropagation(); };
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
    menu.onclick = ev => { const d = ev.target.closest('[data-i]'); if (!d) return; const it = ED.ctx.items[+d.dataset.i]; if (it.a) { it.a(); edCloseAll(); } };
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
function genData() {
  const n = +document.getElementById('data-n').value;
  const fn = document.getElementById('data-fn').value;
  const noise = +document.getElementById('data-noise').value;
  const task = document.getElementById('data-task').value;
  data.xs = []; data.ys = [];
  if (isSeq()) {
    data.inDim = 1; data.outDim = 1;
    data.nSeq = Math.max(1, Math.round(n / 20));
    if (task === 'next') {
      // 一条长序列：用函数值演化 x_{t+1}=f(x_t) 或 sin 步进
      let v = 0.3;
      for (let i = 0; i < Math.max(40, n); i++) {
        const nx = Math.sin(v * 2) + randn() * noise * 0.3;
        data.xs.push([v]); data.ys.push([nx]); v = nx;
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
  } else {
    data.inDim = 2; data.outDim = 1;
    for (let i = 0; i < n; i++) {
      const x1 = -2 + 4 * Math.random(), x2 = -2 + 4 * Math.random();
      const label = (x1 * x1 + x2 * x2) < 1.2 ? 1 : 0;
      data.xs.push([x1, x2]); data.ys.push([label]);
    }
  }
  data.task = task;
  // 若网络输入输出维度不匹配，提示重建
  const ins = net.inputs().length, outs = net.outputs().length;
  if (ins !== data.inDim || outs !== data.outDim) {
    toast(`数据维度(${data.inDim}→${data.outDim})与网络(${ins}→${outs})不一致，已按数据重建`);
    buildNetwork();
  }
  drawSignal();
}
function parseCSV(text) {
  const lines = text.trim().split(/\r?\n/);
  data.xs = []; data.ys = [];
  const rows = lines.map(l => l.split(/[,\t]/).map(Number).filter(v => !isNaN(v)));
  const outDim = 1;
  const inDim = rows[0].length - outDim;
  data.inDim = inDim; data.outDim = outDim;
  for (const r of rows) { data.xs.push(r.slice(0, inDim)); data.ys.push(r.slice(inDim)); }
  data.task = 'regression';
  if (isSeq()) { if (seq) { buildNetwork(); } drawSignal(); return; }
  document.getElementById('data-task').value = 'regression';
  toast(`导入 ${rows.length} 条 · ${data.inDim}→${data.outDim}`);
  if (net.inputs().length !== data.inDim || net.outputs().length !== data.outDim) buildNetwork();
  drawSignal();
}

/* ================= 网络构建 ================= */
function buildNetwork() {
  if (isSeq()) {
    const H = Math.max(1, +(document.getElementById('arch-hidden').value.split(',')[0] || 4));
    document.getElementById('arch-hidden').value = H;
    seq = new SeqNet(netType);
    seq.build(data.inDim || 1, H, data.outDim || 1, 'tanh');
    seq.T = Math.max(2, Math.min(30, +document.getElementById('seq-T').value || 8));
    net = seq;                                        // 统一引用，绘制/训练走 seq
    if (data.xs.length) makeSeqSamples();
    drawAll(); drawSignal();
    return;
  }
  const hidden = document.getElementById('arch-hidden').value.split(',').map(s => +s.trim()).filter(n => n > 0);
  const act = document.getElementById('arch-act').value;
  const outAct = document.getElementById('arch-outact').value;
  net.buildFromArch(data.inDim, hidden, data.outDim, act, outAct);
  autoLayout(); drawAll();
}

/* 把标量序列数据切成 (窗口→下一值) 样本；用全部序列做单步预测 */
function makeSeqSamples() {
  if (!seq) return;
  const T = seq.T;
  const flat = data.xs.map(r => r[0]);
  const tgt = data.ys.map(r => r[0]);
  seq.series = flat;
  seq.targetSeries = tgt;
  seq.samples = [];
  const ts = document.getElementById('data-task').value;
  seq.task = ts;
  if (ts === 'next') {
    for (let s = 0; s + T < flat.length; s++) {
      seq.samples.push({
        x: flat.slice(s, s + T).map(v => [v]),
        y: tgt.slice(s + 1, s + T + 1).map(v => [v])
      });
    }
  } else {
    // sine-wave：每一段是独立序列，预测同一段的逐点值
    const per = Math.max(4, Math.floor(flat.length / Math.max(1, data.nSeq || 1)));
    for (let s = 0; s + T <= flat.length; s += per) {
      seq.samples.push({
        x: flat.slice(s, s + T).map(v => [v]),
        y: tgt.slice(s, s + T).map(v => [v])
      });
    }
  }
  if (!seq.samples.length) seq.samples.push({ x: Array.from({ length: T }, () => [0]), y: Array.from({ length: T }, () => [0]) });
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
  const N = data.xs.length;
  const batchSize = +document.getElementById('tr-batch').value;
  const bs = batchSize === 0 ? N : batchSize;
  let total = 0, cnt = 0;
  const idx = [...Array(N).keys()];
  for (let i = N - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1));[idx[i], idx[j]] = [idx[j], idx[i]]; }
  const lossType = (data.task === 'binary' && net.outputs()[0].act === 'softmax') ? 'ce' : 'mse';
  for (let b = 0; b < N; b += bs) {
    let s = 0;
    const slice = idx.slice(b, b + bs);
    for (const i of slice) {
      net.forward(data.xs[i]);
      s += net.backward(data.ys[i], lr, lossType);
    }
    total += s / slice.length; cnt++;
  }
  return total / Math.max(1, cnt);
}
async function train() {
  if (training) return;
  if (!data.xs.length) { toast('请先生成或导入数据'); return; }
  training = true; stopFlag = false;
  const epochs = +document.getElementById('tr-epochs').value;
  const lr = +document.getElementById('tr-lr').value;
  lossHistory = [];
  setMode('run');
  for (let e = 0; e < epochs && !stopFlag; e++) {
    const loss = oneEpoch(lr);
    lossHistory.push(loss);
    document.getElementById('stat-epoch').textContent = `epoch ${e + 1}/${epochs}`;
    document.getElementById('stat-loss').textContent = `loss ${loss.toFixed(4)}`;
    if (e % 2 === 0) { drawLoss(); drawAll(); drawSignal(); await sleep(0); }
  }
  training = false;
  drawAll(); drawSignal();
}
function sleep(ms) { return new Promise(r => requestAnimationFrame(() => setTimeout(r, ms))); }

/* ================= 图表：误差曲线 ================= */
function drawLoss() {
  const W = cvLoss._w, H = cvLoss._h;
  ctxL.clearRect(0, 0, W, H);
  if (lossHistory.length < 1) return;
  const mx = Math.max(...lossHistory), mn = Math.min(...lossHistory);
  const pad = 8, rng = Math.max(1e-6, mx - mn);
  ctxL.beginPath();
  lossHistory.forEach((v, i) => {
    const x = pad + i / Math.max(1, lossHistory.length - 1) * (W - 2 * pad);
    const y = H - pad - (v - mn) / rng * (H - 2 * pad);
    i ? ctxL.lineTo(x, y) : ctxL.moveTo(x, y);
  });
  ctxL.strokeStyle = '#2563eb'; ctxL.lineWidth = 1.5; ctxL.stroke();
  ctxL.fillStyle = '#71717a'; ctxL.font = '10px sans-serif'; ctxL.textAlign = 'left';
  ctxL.fillText('max ' + mx.toFixed(3), pad, 12);
  ctxL.fillText('min ' + mn.toFixed(3), pad, H - 4);
}/* ================= 图表：信号与预测 ================= */
/* ---- 曲线选中：SIG 保存本帧各曲线像素坐标，供命中检测 ---- */
const SIG = { curves: [], sel: null, hover: null, probe: null };
const SIG_COLORS = { pred: '#f59e0b', real: '#22c55e', raw: '#22c55e' };
const SIG_NAMES = { pred: '预测曲线', real: '真实值', raw: '原始序列' };
function sigReset() { SIG.curves.length = 0; SIG.probe = null; }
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
  const c = SIG.curves.find(c => c.key === 'pred' || c.key === 'raw');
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
  if (isSeq() && seq) { drawSeqSignal(); return; }
  if (!data.xs.length) return;
  const pad = 10;
  // 收集范围
  const allX = data.xs.map(r => r[0]), allY = data.ys.map(r => r[0]);
  let xmin = Math.min(...allX), xmax = Math.max(...allX);
  let ymin = Math.min(...allY), ymax = Math.max(...allY);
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
    for (let i = 0; i <= steps; i++) {
      const x = xmin + (xmax - xmin) * i / steps;
      pts.push({ x: sx(x), y: sy(net.forward([x])[0]), vx: x, vy: net.forward([x])[0] });
    }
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
  drawSigProbe();
}

/* 序列模式的信号图：显示当前序列窗口的真实值与预测 */
function drawSeqSignal() {
  const W = cvSig._w, H = cvSig._h;
  ctxS.clearRect(0, 0, W, H);
  const sm = seq.samples && seq.samples[seq.si || 0];
  if (!sm) { ctxS.fillStyle = '#a1a1aa'; ctxS.font = '10px sans-serif'; ctxS.fillText('数据太短，请增加样本数或减小时间步', 10, H / 2); return; }
  const T = sm.x.length;
  const flat = seq.series || [];
  // 展示整条序列的真实曲线，高亮当前窗口
  const allY = flat.length ? flat : sm.x.map(r => r[0]);
  let ymin = Math.min(...allY), ymax = Math.max(...allY);
  const p2 = (ymax - ymin) * 0.15 || 0.5; ymin -= p2; ymax += p2;
  const N = Math.max(1, flat.length - 1);
  const sx = i => 10 + (T - 1 ? (i / (T - 1)) : 0) * (W - 20);
  const sy = v => H - 8 - (v - ymin) / Math.max(1e-6, ymax - ymin) * (H - 16);
  ctxS.strokeStyle = '#e4e4e7'; ctxS.beginPath(); ctxS.moveTo(10, sy(0)); ctxS.lineTo(W - 10, sy(0)); ctxS.stroke();
  if (flat.length > 1) {
    ctxS.beginPath();
    const rpts = flat.map((v, i) => ({ x: 10 + i / N * (W - 20), y: sy(v), i }));
    sigAdd('raw', rpts);
    ctxS.beginPath(); rpts.forEach((p, i) => i ? ctxS.lineTo(p.x, p.y) : ctxS.moveTo(p.x, p.y));
    if (SIG.sel === 'raw' || SIG.hover === 'raw') sigStroke('raw', 1);
    else { ctxS.strokeStyle = 'rgba(34,197,94,.3)'; ctxS.lineWidth = 1; ctxS.stroke(); }
  }
  seq.resetState();
  const pred = seq.forwardSeq(sm.x, mode === 'run');
  const ppts = pred.map((y, i) => ({ x: sx(i), y: sy(y[0]), i, vy: y[0] }));
  sigAdd('pred', ppts);
  ctxS.beginPath(); ppts.forEach((p, i) => i ? ctxS.lineTo(p.x, p.y) : ctxS.moveTo(p.x, p.y));
  sigStroke('pred', 2);
  ctxS.fillStyle = 'rgba(34,197,94,.9)';
  sm.y.forEach((y, i) => { ctxS.beginPath(); ctxS.arc(sx(i), sy(y[0]), 2, 0, 7); ctxS.fill(); });
  const last = T - 1;
  if (!SIG.probe) {
    const s = SIG.sel ? `　｜ 已选：${SIG_NAMES[SIG.sel] || SIG.sel}（Esc 取消）` : '';
    document.getElementById('pred-info').innerHTML =
      `窗口#${(seq.si || 0) + 1}/${seq.samples.length} · 预测 x${sub(last + 1)}=${pred[last][0].toFixed(3)} · 真实=${sm.y[last][0].toFixed(3)}<span class="sig-tip">点击图框内曲线可选中</span>${s}`;
  }
  drawSigProbe();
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
function seqStepFwd() { if (seq && seq.samples && seq.samples.length) { seq.si = ((seq.si || 0) + 1) % seq.samples.length; drawAll(); drawSignal(); } }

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
        : `选中：<b>${SIG_NAMES[SIG.probe.key]}</b> · x=${best.vx.toFixed(3)} → y=${best.vy.toFixed(3)}`;
      drawSignal();
    }
    return;
  }
  const h = sigHit(p);
  const k = h ? h.key : null;
  cvSig.style.cursor = k ? 'pointer' : 'default';
  if (k !== SIG.hover) { SIG.hover = k; drawSignal(); }
});
cvSig.addEventListener('mouseleave', () => { if (SIG.hover) { SIG.hover = null; drawSignal(); } sigDrag = false; });
cvSig.addEventListener('mousedown', ev => {
  const p = sigPos(ev), h = sigHit(p);
  SIG.sel = h ? h.key : null;
  sigDrag = !!SIG.sel;
  SIG.probe = SIG.sel ? sigProbeAt(h, p.x) : null;
  drawSignal();
});
window.addEventListener('mouseup', () => { sigDrag = false; });
/* 信号图选中曲线时，主画布的单击清空应跳过 */
const _edCloseAll = edCloseAll;
edCloseAll = function (fromMain) { if (fromMain !== true && SIG.sel) return; _edCloseAll(); };
cvSig.addEventListener('dblclick', ev => { SIG.sel = null; SIG.probe = null; drawSignal(); ev.preventDefault(); });
document.addEventListener('keydown', ev => {
  if (ev.target.tagName === 'INPUT' || ev.target.tagName === 'SELECT' || ev.target.tagName === 'TEXTAREA') return;
  if (ev.key === 'Escape' && (SIG.sel || SIG.probe)) { SIG.sel = null; SIG.probe = null; drawSignal(); }
});

/* ================= 模式 / 工具 ================= */
function setMode(m) {
  mode = m;
  document.getElementById('btn-mode-edit').classList.toggle('active', m === 'edit');
  document.getElementById('btn-mode-run').classList.toggle('active', m === 'run');
  document.getElementById('canvas-hint').style.display = m === 'edit' ? 'block' : 'none';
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
function setNetType(t) {
  netType = t;
  document.querySelectorAll('.typebtn').forEach(b => b.classList.toggle('active', b.dataset.type === t));
  document.getElementById('type-hint').textContent = TYPE_HINT[t];
  const s = isSeq();
  document.getElementById('row-hidden').querySelector('label').textContent = s ? '循环单元数' : '隐藏层配置';
  document.getElementById('row-act').style.display = s ? 'none' : 'flex';
  document.getElementById('row-seq').style.display = s ? 'flex' : 'none';
  document.getElementById('seq-hint').style.display = s ? 'block' : 'none';
  document.getElementById('canvas-hint').style.display = (mode === 'edit' && !s) ? 'block' : 'none';
  const task = document.getElementById('data-task');
  if (s) {
    if (task.value !== 'next' && task.value !== 'sine') { task.dataset.prev = task.value; task.value = 'sine'; }
  } else if (task.value === 'next' || task.value === 'sine') { task.value = task.dataset.prev || 'regression'; }
  data.task = task.value;
  if (s) {
    if (!seq) seq = new SeqNet(t);
    seq.kind = t; seq.build(data.inDim || 1, +(document.getElementById('arch-hidden').value.split(',')[0] || 4), data.outDim || 1, 'tanh');
    net = seq; buildNetwork();
  } else {
    seq = null;
    net = new Net();
    buildNetwork(); autoLayout && autoLayout();
  }
  lossHistory = []; drawLoss(); drawAll(); drawSignal();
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
document.getElementById('btn-auto').onclick = () => { autoLayout(); drawAll(); };
document.getElementById('btn-clear').onclick = () => { net.nodes = []; net.edges = []; net._id = 1; drawAll(); };
document.getElementById('btn-example').onclick = () => {
  document.getElementById('arch-hidden').value = '4,3';
  document.getElementById('arch-act').value = 'tanh';
  document.getElementById('arch-outact').value = 'linear';
  buildNetwork(); toast('已生成示例网络 1→4→3→1');
};
document.getElementById('btn-build').onclick = buildNetwork;
document.getElementById('btn-gen').onclick = genData;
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
  const loss = oneEpoch(+document.getElementById('tr-lr').value);
  lossHistory.push(loss);
  document.getElementById('stat-epoch').textContent = `epoch ${lossHistory.length}`;
  document.getElementById('stat-loss').textContent = `loss ${loss.toFixed(4)}`;
  drawLoss(); drawAll(); drawSignal();
};
document.getElementById('btn-reset').onclick = () => {
  if (isSeq() && seq) { seq.resetWeights(); if (seq.samples && seq.samples.length) { seq.resetState(); seq.forwardSeq(seq.samples[seq.si || 0].x, true); } }
  else net.resetWeights();
  lossHistory = []; drawLoss(); drawAll(); drawSignal();
};
document.getElementById('btn-stop').onclick = () => { stopFlag = true; training = false; };
document.querySelectorAll('.typebtn').forEach(b => b.onclick = () => setNetType(b.dataset.type));
document.getElementById('seq-T').onchange = () => { if (isSeq()) buildNetwork(); };

/* ================= 初始化 ================= */
setTimeout(() => {
  fitAll();
  genData();          // 默认生成数据并构建匹配网络
  buildNetwork();
  autoLayout();
  drawAll();
}, 50);