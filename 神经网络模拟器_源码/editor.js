/* ================= 画布内编辑器：激活函数 / 权重 / 偏置 =================
 * 点击神经元 → 节点卡（激活函数、偏置、标签、锁定）
 * 点击连线   → 连线卡（权重、锁定）
 * 右键       → 上下文菜单（删除 / 锁定 / 快捷激活函数）
 * 双击神经元 → 重命名标签
 */
const ACT_INFO = {
  sigmoid:  { f: '1/(1+e⁻ˣ)',      r: '(0, 1)',     d: '经典S型，输出压缩到0~1' },
  tanh:     { f: '(eˣ−e⁻ˣ)/(eˣ+e⁻ˣ)', r: '(−1, 1)',  d: '零中心S型，收敛更快' },
  relu:     { f: 'max(0, x)',      r: '[0, +∞)',   d: '最常用，稀疏激活' },
  linear:   { f: 'x',              r: '(−∞, +∞)',  d: '恒等，不做非线性变换' },
  leakyrelu:{ f: 'x>0 ? x : 0.01x', r: '(−∞, +∞)',  d: '负区间留小斜率，防神经元死掉' },
  elu:      { f: 'x>0 ? x : eˣ−1', r: '(−1, +∞)',  d: '负区间平滑饱和' },
  softplus: { f: 'ln(1+eˣ)',       r: '(0, +∞)',   d: 'ReLU 平滑版' },
  softsign: { f: 'x/(1+|x|)',      r: '(−1, 1)',   d: '比 tanh 更平缓' },
  selu:     { f: 'λ·x / λ·α·(eˣ−1)', r: '自归一化', d: '配合α-dropout可自归一化' },
  swish:    { f: 'x·σ(x)',         r: '(≈−0.28,+∞)', d: '平滑非单调，深层表现好' },
  hardtanh: { f: 'clip(x,−1,1)',   r: '[−1, 1]',    d: '截断线性，便宜稳定' },
  step:     { f: 'x≥0 ? 1 : 0',    r: '{0, 1}',     d: '阶跃，梯度恒0（演示用）' },
  gaussian: { f: 'e⁻ˣ²',           r: '(0, 1]',     d: '径向基型激活' },
  softmax:  { f: 'eˣⁱ/Σeˣʲ',       r: '概率分布',   d: '仅用于输出层（分类）' }
};
const ED = { card: null, ctx: null, edit: null, dragW: null };

function edCloseAll() { ED.card = null; ED.ctx = null; ED.edit = null; hideTip(); drawAll(); }
function edCardTitle(sub, name, extra) {
  return `<div class="ed-head"><span class="ed-t">${sub}</span><span class="ed-n">${name}</span>${extra || ''}<span class="ed-x" data-act="close">✕</span></div>`;
}
/* ---------- 神经元编辑卡 ---------- */
function edOpenNode(n, px, py) {
  const isIn = n.type === 'in', isOut = n.type === 'out';
  const opts = ACT_LIST.map(k => `<option value="${k}"${k === n.act ? ' selected' : ''}>${k}${k === n.act ? '  ✓' : ''}</option>`).join('');
  const info = ACT_INFO[n.act] || {};
  ED.card = {
    kind: 'node', id: n.id,
    html: `<div class="ed-card">${edCardTitle(isIn ? '输入神经元' : isOut ? '输出神经元' : '隐藏神经元', n.label || ('#' + n.id))}
      ${isIn ? '<div class="ed-row"><span class="ed-k">值</span><input class="ed-v" data-act="inval" type="number" step="0.1" value="' + (n.v || 0).toFixed(3) + '"></div>' : ''}
      <div class="ed-row"><span class="ed-k">激活函数</span>
        <select class="ed-v" data-act="act" ${isIn ? 'disabled' : ''}>${isIn ? '<option>直通 (无)</option>' : opts}</select></div>
      ${!isIn ? `<div class="ed-formula"><b>${n.act}</b>　${info.f || ''}<br><span class="ed-r">输出范围 ${info.r || ''} · ${info.d || ''}</span></div>` : ''}
      <div class="ed-row"><span class="ed-k">偏置 b</span>
        <input class="ed-v" data-act="bias" type="number" step="0.01" value="${n.bias.toFixed(3)}" ${n.lockBias ? 'disabled' : ''}></div>
      <div class="ed-row"><span class="ed-k">锁定偏置</span><input type="checkbox" data-act="lockBias" ${n.lockBias ? 'checked' : ''}></div>
      <div class="ed-row"><span class="ed-k">标签</span><input class="ed-v" data-act="label" type="text" value="${n.label || ''}" placeholder="点我重命名"></div>
      <div class="ed-bar"><button data-act="lockNode">${n.locked ? '🔓 解锁神经元' : '🔒 锁定神经元'}</button><button data-act="delNode" class="danger">删除</button></div>
    </div>`, px, py };
  drawAll();
}
/* ---------- 连线编辑卡 ---------- */
function edOpenEdge(e, px, py) {
  const a = net.getNode(e.from), b = net.getNode(e.to);
  ED.card = {
    kind: 'edge', id: e.id,
    html: `<div class="ed-card">${edCardTitle('连接权重', (a.label || '#' + a.id) + ' → ' + (b.label || '#' + b.id), '<span class="ed-wb" data-act="rand">随机</span>')}
      <div class="ed-row"><span class="ed-k">权重 w</span>
        <input class="ed-v big" data-act="w" type="number" step="0.01" value="${e.w.toFixed(4)}" ${e.lockW ? 'disabled' : ''}></div>
      <div class="ed-slider"><input type="range" min="-3" max="3" step="0.01" value="${Math.max(-3, Math.min(3, e.w))}" data-act="wrange" ${e.lockW ? 'disabled' : ''}></div>
      <div class="ed-row"><span class="ed-k">锁定权重</span><input type="checkbox" data-act="lockW" ${e.lockW ? 'checked' : ''}></div>
      <div class="ed-formula">${e.w >= 0 ? '<span class="pos">正激励</span>' : '<span class="neg">负抑制</span>'} · 线宽∝|w| · 训练时锁定则不更新</div>
      <div class="ed-bar"><button data-act="delEdge" class="danger">删除连线</button></div>
    </div>`, px, py };
  drawAll();
}
/* ---------- 右键菜单 ---------- */
function edOpenCtx(items, px, py) { ED.ctx = { items, x: px, y: py }; ED.card = null; drawAll(); }
function edCtxItemsForNode(n) {
  const acts = ['relu', 'tanh', 'sigmoid', 'linear', 'leakyrelu', 'elu', 'swish'].filter(k => k !== n.act);
  return [{ t: '设为激活：' + n.act, s: 'current' }]
    .concat(acts.slice(0, 4).map(k => ({ t: k, a: () => { n.act = k; if (k === 'softmax') n.type = 'out'; drawAll(); } })))
    .concat([{ t: n.lockBias ? '解锁偏置' : '锁定偏置', a: () => n.lockBias = !n.lockBias },
             { t: n.locked ? '解锁神经元' : '锁定神经元', a: () => n.locked = !n.locked },
             { t: '偏置归零', a: () => n.bias = 0 },
             { t: '重命名…', a: () => startRename(n) },
             { t: '删除神经元', a: () => net.removeNode(n.id), d: true }]);
}
function startRename(n) {
  ED.edit = { kind: 'node', id: n.id, field: 'label' };
  ED.card = { kind: 'node', id: n.id, html: edOpenNode(n, ED.card ? ED.card.x : 0, ED.card ? ED.card.y : 0).html, x: (ED.card ? ED.card.x : 0), y: (ED.card ? ED.card.y : 0) };
  drawAll();
  const inp = document.querySelector('.ed-card input[data-act="label"]');
  if (inp) { inp.focus(); inp.select(); }
}
/* ---------- 卡片值提交 ---------- */
function edApply(card, act, val) {
  if (card.kind === 'node') {
    const n = net.getNode(card.id); if (!n) return;
    if (act === 'act') { n.act = val; if (val === 'softmax') n.type = 'out'; }
    else if (act === 'bias') n.bias = isFinite(+val) ? +val : 0;
    else if (act === 'label') n.label = String(val).slice(0, 12);
    else if (act === 'inval') n.v = isFinite(+val) ? +val : 0;
    else if (act === 'lockBias') n.lockBias = !!val;
    else if (act === 'lockNode') n.locked = !n.locked;
    else if (act === 'delNode') { if (net.nodes.length > 1) net.removeNode(n.id); }
    if (act !== 'delNode') edOpenNode(n, card.x, card.y);
    else edCloseAll();
  } else {
    const e = net.edges.find(x => x.id === card.id); if (!e) return;
    if (act === 'w') e.w = isFinite(+val) ? +val : 0;
    else if (act === 'wrange') e.w = +val;
    else if (act === 'lockW') e.lockW = !!val;
    else if (act === 'rand') e.w = Math.round(randn() * 0.5 * 100) / 100;
    else if (act === 'delEdge') { net.removeEdge(e.id); edCloseAll(); return; }
    edOpenEdge(e, card.x, card.y);
  }
  drawAll(); if (mode === 'run' && data.xs.length) net.forward(data.xs[0]);
}
/* ---------- 悬浮提示 ---------- */
let TIP = null;
function showTip(html, x, y) { TIP = { html, x, y }; }
function hideTip() { TIP = null; }
function nodeTip(n) {
  const info = ACT_INFO[n.act] || {};
  return `<b>${n.label || ('#' + n.id)}</b>　${n.type === 'in' ? '输入' : n.type === 'out' ? '输出' : '隐藏'}
${n.type === 'in' ? '当前值 ' + (n.v || 0).toFixed(3) : '激活 ' + n.act + '：' + (info.f || '')}
偏置 b=${n.bias.toFixed(3)}${n.lockBias ? ' 🔒锁定' : ''}　入边${net.edges.filter(e => e.to === n.id).length}/出边${net.edges.filter(e => e.from === n.id).length}
${n.locked ? '🔒 神经元已锁定（不可拖动/删除）' : '单击编辑 · 右键更多 · 双击重命名'}`;
}
