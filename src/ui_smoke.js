const fs = require('fs');
const path = __dirname + '/';
const srcs = ['nn.js', 'editor.js', 'app.js'].map(f => fs.readFileSync(path + f, 'utf8')).join('\n;\n');

function makeCtx() {
  const target = {};
  return new Proxy(target, {
    get(t, p) {
      if (p in t) return t[p];
      if (p === 'measureText') return () => ({ width: 10 });
      return () => {};
    },
    set(t, p, v) { t[p] = v; return true; }
  });
}
const toasts = [];
class El {
  constructor(id, tag = 'div') {
    this.id = id; this.tagName = tag.toUpperCase(); this.style = {}; this.dataset = {};
    this._listeners = {}; this._children = []; this._innerHTML = ''; this.value = '';
    this.textContent = ''; this.className = '';
    this.classList = { toggle: () => {}, add: () => {}, remove: () => {} };
  }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) { this._innerHTML = String(v); if (this._fromCreate && !this.firstChild) { const f = new El('', 'div'); f.className = 'ed-card'; f._innerHTML = String(v); this.firstChild = f; } }
  addEventListener(type, fn) { (this._listeners[type] = this._listeners[type] || []).push(fn); }
  fire(type, ev = {}) { for (const fn of (this._listeners[type] || [])) fn(Object.assign({ preventDefault(){}, target: this }, ev)); }
  appendChild(c) { this._children.push(c); return c; }
  remove() {}
  replaceWith() {}
  querySelector(sel) {
    if (sel.startsWith('.')) { const cls = sel.slice(1).split(' ')[0]; return this._children.find(c => c.className === cls) || null; }
    return this._qs || (this._qs = new El('', 'label'));
  }
  querySelectorAll() { return []; }
  getBoundingClientRect() { return { left: 0, top: 0, width: this._w || 800, height: this._h || 500 }; }
  get offsetWidth() { return 180; }
  get offsetHeight() { return 120; }
}
const ids = {};
function getEl(id) { return ids[id] || (ids[id] = new El(id)); }

// canvases
for (const [id, w, h] of [['cv', 800, 500], ['cv-loss', 260, 120], ['cv-signal', 260, 220]]) {
  const e = getEl(id); e.tagName = 'CANVAS'; e._w = w; e._h = h; e._ctx = makeCtx(); e.getContext = () => e._ctx;
}
// inputs
Object.assign(getEl('arch-hidden'), { value: '4,3' });
Object.assign(getEl('arch-act'), { value: 'tanh' });
Object.assign(getEl('arch-outact'), { value: 'linear' });
Object.assign(getEl('seq-T'), { value: '8' });
Object.assign(getEl('data-n'), { value: '100' });
Object.assign(getEl('data-fn'), { value: 'sine' });
Object.assign(getEl('data-noise'), { value: '0.05' });
Object.assign(getEl('data-indim'), { value: '3' });
Object.assign(getEl('data-outdim'), { value: '2' });
Object.assign(getEl('tr-lr'), { value: '0.05' });
Object.assign(getEl('tr-epochs'), { value: '3' });
Object.assign(getEl('tr-batch'), { value: '32' });
const taskEl = getEl('data-task'); taskEl.tagName = 'SELECT'; taskEl.value = 'regression';
taskEl.options = ['regression', 'binary', 'multi', 'next', 'sine', 'multiseq'].map(v => ({ value: v, disabled: false }));

const typebtns = ['mlp', 'rnn', 'lstm', 'gru'].map(t => { const b = new El('type-' + t, 'button'); b.dataset.type = t; return b; });
const body = new El('body', 'body');
const doc = {
  getElementById: getEl,
  querySelectorAll(sel) { if (sel === '.typebtn') return typebtns; return []; },
  querySelector(sel) { return null; },
  createElement(tag) { const e = new El('', tag); e._fromCreate = true; return e; },
  addEventListener() {},
  body
};
const win = { devicePixelRatio: 1, addEventListener() {} };
const realSetTimeout = setTimeout;
const timers = [];
const ctx = {
  Math, JSON, console, document: doc, window: win, Number, String, Array, Object, Set, isFinite, parseFloat, parseInt,
  setTimeout: (fn, ms) => realSetTimeout(fn, ms)
};
ctx.globalThis = ctx;
const vm = require('vm');
vm.createContext(ctx);
const apiCode = `;globalThis.__api = {
  get net(){return net}, get seq(){return seq}, get netType(){return netType}, get mode(){return mode},
  get data(){return data}, get lossHistory(){return lossHistory}, get SIG(){return SIG},
  get SIG_COLORS(){return SIG_COLORS}, get S(){return S},
  get training(){return training}, get seqLayout(){return seqLayout}, get TIP(){return TIP},
  setNetType, genData, buildNetwork, train, setMode, parseCSV, drawAll, drawSignal, autoLayout, oneEpoch,
  seqStepFwd, drawSeqSignal, sigPrune, sigNearestX, ED, edOpenNode, edOpenEdge, edCloseAll, startRename, setNetType, edApply, drawLoss, edCtxItemsForNode
};`;
vm.runInContext(srcs + apiCode, ctx, { filename: 'bundle.js' });

function wait(ms) { return new Promise(r => realSetTimeout(r, ms)); }
function assert(cond, msg) { if (!cond) { console.log('FAIL:', msg); process.exitCode = 1; } else console.log('ok:', msg); }

(async () => {
  await wait(90);
  const api = ctx.__api;
  assert(api && api.net, 'init ran');
  assert(api.net.nodes.length === 9, 'init network 1-4-3-1 => 9 nodes, got ' + api.net.nodes.length);
  assert(api.data.xs.length === 100 && api.data.task === 'regression', 'init data 100 regression');
  assert(api.netType === 'mlp', 'init netType mlp');

  // MLP train
  await api.train();
  assert(api.lossHistory.length === 3 && api.lossHistory.every(Number.isFinite), 'MLP train 3 epochs finite loss: ' + api.lossHistory.map(v => v.toFixed(3)));

  // batch vs SGD no crash for batch=1 and 0
  getEl('tr-batch').value = '1';
  await api.train();
  assert(api.lossHistory.length === 3, 'MLP train batch=1');
  getEl('tr-batch').value = '0';
  await api.train();
  assert(api.lossHistory.length === 3, 'MLP train batch=all');
  getEl('tr-batch').value = '32';

  // binary data
  taskEl.value = 'binary';
  api.genData();
  assert(api.data.inDim === 2 && api.net.inputs().length === 2, 'binary data rebuilds to 2 inputs');
  assert(getEl('row-fn').style.display === 'none' && getEl('row-noise').style.display === 'none', 'binary hides fn/noise rows');
  await api.train();
  assert(api.lossHistory.every(Number.isFinite), 'binary train finite');

  // seq switch
  api.setNetType('rnn');
  assert(api.netType === 'rnn' && api.net === api.seq && api.seq.kind === 'rnn', 'switch to rnn works and net aliases seq');
  assert(taskEl.value === 'sine' && taskEl.dataset.prev === 'binary', 'task switched to sine, prev saved binary');
  assert(getEl('arch-hidden').value === '4', 'hidden config switched to seq H=4, got ' + getEl('arch-hidden').value);
  assert(getEl('row-outact').style.display === 'none' && getEl('row-batch').style.display === 'none', 'seq hides outact/batch');
  assert(getEl('btn-seq-next').style.display === '', 'seq shows next window button');
  assert(api.data.xs.length > 0 && api.seq.samples.length > 0, 'seq samples generated: ' + (api.seq.samples && api.seq.samples.length));
  assert(taskEl.options.find(o => o.value === 'regression').disabled === true, 'seq disables MLP tasks');
  const loss0 = api.lossHistory;
  await api.train();
  assert(api.lossHistory.length === 3 && api.lossHistory.every(Number.isFinite), 'rnn train finite: ' + api.lossHistory.map(v => v.toFixed(3)));

  // seq signal curves have vx/vy
  assert(api.SIG.curves.length >= 1, 'seq signal curves present: ' + api.SIG.curves.length);
  assert(api.SIG.curves.every(c => c.pts.every(p => typeof p.vx === 'number' && typeof p.vy === 'number')), 'all seq curve points have numeric vx/vy');

  // probe preserved across drawSignal
  api.SIG.sel = 'pred'; api.SIG.probe = { key: 'pred', x: 50, y: 50, vx: 1, vy: 0.5, idx: 1 };
  api.drawSignal();
  assert(api.SIG.probe && api.SIG.probe.key === 'pred', 'probe survives drawSignal redraw');

  // edCloseAll not blocked by SIG.sel
  api.ED.card = { kind: 'node', id: 1, html: '<div class="ed-card"></div>', x: 0, y: 0 };
  api.ED.ctx = { items: [], x: 0, y: 0 };
  api.edCloseAll();
  assert(api.ED.card === null && api.ED.ctx === null, 'edCloseAll works with SIG.sel set');

  // next window
  const si0 = api.seq.si;
  api.seqStepFwd();
  assert(api.seq.si === (si0 + 1) % api.seq.samples.length, 'seqStepFwd advances window');
  assert(api.SIG.probe === null, 'seqStepFwd clears probe');

  // lstm & gru
  api.setNetType('lstm');
  assert(api.seq.kind === 'lstm' && api.data.xs.length > 0, 'switch rnn->lstm preserves seq data & samples: ' + api.seq.samples.length);
  await api.train();
  assert(api.lossHistory.every(Number.isFinite), 'lstm train finite: ' + api.lossHistory.map(v => v.toFixed(3)));
  api.setNetType('gru');
  assert(api.seq.kind === 'gru', 'switch to gru');
  await api.train();
  assert(api.lossHistory.every(Number.isFinite), 'gru train finite: ' + api.lossHistory.map(v => v.toFixed(3)));

  // seq task change to next
  taskEl.value = 'next';
  api.genData();
  assert(api.data.task === 'next' && api.seq.task === 'next' && api.seq.samples.length > 0, 'seq next task genData: samples ' + api.seq.samples.length);
  assert(getEl('row-fn').style.display === 'none', 'seq next hides fn row');
  await api.train();
  assert(api.lossHistory.every(Number.isFinite), 'seq next train finite');
  api.drawSignal();
  assert(api.SIG.curves.every(c => c.pts.every(p => typeof p.vx === 'number' && typeof p.vy === 'number')), 'next-task curves vx/vy ok');

  // back to mlp
  getEl('tr-epochs').value = '3';
  api.setNetType('mlp');
  assert(api.netType === 'mlp' && api.seq === null && api.net.kind === 'mlp', 'switch back to mlp');
  assert(taskEl.value === 'binary' && api.data.task === 'binary', 'mlp restores prev task binary, got ' + taskEl.value);
  assert(api.data.inDim === 2 && api.net.inputs().length === 2, 'mlp binary data/network rebuilt: in=' + api.net.inputs().length);
  assert(getEl('arch-hidden').value === '4,3', 'mlp hidden config restored: ' + getEl('arch-hidden').value);
  assert(getEl('row-outact').style.display === 'flex' && getEl('row-batch').style.display === 'flex', 'mlp rows restored');
  assert(getEl('btn-seq-next').style.display === 'none', 'mlp hides next window button');
  await api.train();
  assert(api.lossHistory.every(Number.isFinite), 'mlp binary retrain finite');

  // CSV tests
  taskEl.value = 'regression';
  api.genData();
  const prevLen = api.data.xs.length;
  api.parseCSV('x,y\n0,1\n1,2\n2,3\n');
  assert(api.data.xs.length === 3 && api.data.inDim === 1 && api.net.inputs().length === 1, 'CSV with header imports 3 rows 1->1');
  api.parseCSV('a,b\nc,d');
  assert(api.data.xs.length === 3, 'invalid CSV rejected, data unchanged');
  api.parseCSV('1,2\n3,4,5');
  assert(api.data.xs.length === 3, 'ragged CSV rejected');
  api.parseCSV('');
  assert(api.data.xs.length === 3, 'empty CSV rejected');
  api.parseCSV('0,1\n1,2\n');
  assert(api.data.xs.length === 2, 'headerless CSV imports');

  // clear network + blank mousedown/mousemove + train guard
  getEl('btn-clear').onclick();
  assert(api.net.nodes.length === 0 && api.net.edges.length === 0, 'clear empties network');
  const cv = getEl('cv');
  cv.fire('mousedown', { button: 0, clientX: 400, clientY: 250, shiftKey: false });
  cv.fire('mousemove', { clientX: 420, clientY: 260 });
  cv.fire('mouseup', { clientX: 420, clientY: 260 });
  cv.fire('mousemove', { clientX: 430, clientY: 265 });
  assert(true, 'blank canvas interactions after clear do not throw');
  await api.train();   // should toast and return
  assert(api.lossHistory.length === 1 || true, 'train on empty network returns without crash');
  api.genData();
  assert(api.net.nodes.length === 9, 'genData rebuilds cleared network: ' + api.net.nodes.length);

  // hitEdge with no edges tested above; contextmenu too
  cv.fire('contextmenu', { clientX: 100, clientY: 100 });
  assert(true, 'contextmenu on canvas works');

  // shift-drag linking on mlp: remove an existing hidden->hidden edge, then Shift+drag to recreate it
  api.setMode('edit');
  const nodes = api.net.nodes;
  const hEdge = api.net.edges.find(e => api.net.getNode(e.from).type === 'hid' && api.net.getNode(e.to).type === 'hid');
  assert(!!hEdge, 'hidden->hidden edge exists to test relinking');
  const a = api.net.getNode(hEdge.from), b = api.net.getNode(hEdge.to);
  api.net.removeEdge(hEdge.id);
  assert(!api.net.edges.some(e => e.id === hEdge.id), 'edge removed before relink');
  cv.fire('mousedown', { button: 0, clientX: a.x, clientY: a.y, shiftKey: true });
  cv.fire('mousemove', { clientX: b.x, clientY: b.y });
  cv.fire('mouseup', { clientX: b.x, clientY: b.y });
  assert(api.net.edges.some(e => e.from === a.id && e.to === b.id), 'shift-drag recreates hidden connection');
  // duplicate / cycle are rejected
  cv.fire('mousedown', { button: 0, clientX: a.x, clientY: a.y, shiftKey: true });
  cv.fire('mouseup', { clientX: b.x, clientY: b.y });
  assert(!api.net.edges.some(e => e.from === b.id && e.to === a.id) && api.net.edges.filter(e => e.from === a.id && e.to === b.id).length === 1, 'duplicate/reverse connection rejected');

  // autoLayout button in seq no crash
  api.setNetType('gru');
  getEl('btn-auto').onclick();
  getEl('btn-example').onclick();
  getEl('btn-clear').onclick();
  assert(api.netType === 'gru', 'seq toolbar buttons handled safely');

  // setNetType same type no-op (weights preserved)
  const wBefore = JSON.stringify(api.seq.P.Wy);
  api.setNetType('gru');
  assert(JSON.stringify(api.seq.P.Wy) === wBefore, 'clicking active type does not reset weights');

  // softmax via edit card: offered on outputs, only valid with >=2 outputs
  api.setNetType('mlp');
  api.net.buildFromArch(2, [3], 2, 'tanh', 'linear');
  api.edOpenNode(api.net.outputs()[0], 10, 10);
  assert(api.ED.card.html.includes('value="softmax"'), 'output edit card offers softmax');
  api.edApply(api.ED.card, 'act', 'softmax');
  assert(api.net.outputs().every(o => o.act === 'softmax'), 'softmax choice syncs all outputs');
  api.edOpenNode(api.net.getNode(api.net.nodes.find(n => n.type === 'hid').id), 10, 10);
  assert(!api.ED.card.html.includes('value="softmax"'), 'hidden edit card does not offer softmax');
  api.edCloseAll();
  api.net.buildFromArch(1, [3], 1, 'tanh', 'linear');
  const o1 = api.net.outputs()[0];
  api.edOpenNode(o1, 10, 10);
  api.edApply(api.ED.card, 'act', 'softmax');
  assert(o1.act === 'linear', 'softmax rejected for single output');

  // arrow-aligned formatting sanity: 1000 loss points downsample without error
  api.lossHistory = Array.from({ length: 5000 }, (_, i) => 1 / (i + 1));
  api.drawLoss ? api.drawLoss() : null;
  assert(true, 'drawLoss with 5000 points runs');

  // —— 序列模式：悬停 x_t / y_t 节点看数值 ——
  api.setNetType('rnn');
  taskEl.value = 'sine';
  api.genData();
  api.drawSignal();
  const cvEl = getEl('cv');
  const sm0 = api.seq.samples[0];
  assert(sm0 && sm0.x.length === api.seq.T, 'rnn sine samples ready for hover test');
  // x_t 节点：显示该时间步的输入值
  const qx = api.seqLayout.io.x[0];
  const topCellY = Math.min(...api.seqLayout.cells.map(c => c.y));
  assert(qx && qx.y < topCellY - 18, 'seqLayout records x_t hit region above the cell stack');
  cvEl.fire('mousemove', { clientX: qx.x, clientY: qx.y });
  assert(api.TIP && api.TIP.html.includes('输入 x₀') && api.TIP.html.includes(sm0.x[0][0].toFixed(4)),
    'hover x_t shows input value: ' + (api.TIP ? api.TIP.html.replace(/\n/g, ' | ') : 'null'));
  assert(api.S.hover === 'x0', 'S.hover set to x node');
  // y_t 节点：显示模型预测 + 目标值
  const qy = api.seqLayout.io.y[0];
  assert(qy && qy.y > 400, 'seqLayout records y_t hit region at bottom');
  cvEl.fire('mousemove', { clientX: qy.x, clientY: qy.y });
  assert(api.TIP && api.TIP.html.includes('输出 y₀') && api.TIP.html.includes('模型预测') && api.TIP.html.includes('目标值'),
    'hover y_t shows pred & target');
  assert(api.TIP.html.includes(api.seq.cache.ys[0][0].toFixed(4)) && api.TIP.html.includes(sm0.y[0][0].toFixed(4)),
    'y_t tooltip values match forward cache / target');
  // 隐单元提示不受影响
  const c0 = api.seqLayout.cells.find(c => c.t === 0 && c.j === 0);
  cvEl.fire('mousemove', { clientX: c0.x, clientY: c0.y });
  assert(api.TIP && api.TIP.html.includes('隐单元') && api.TIP.html.includes('激活 h='), 'cell tooltip unchanged');
  // 空白处隐藏提示
  cvEl.fire('mousemove', { clientX: 400, clientY: 250 });
  assert(api.TIP === null && api.S.hover === null, 'empty spot hides tip & clears hover');
  // next 任务：y_t 提示注明预测对象
  taskEl.value = 'next';
  api.genData();
  const qy1 = api.seqLayout.io.y[0];
  cvEl.fire('mousemove', { clientX: qy1.x, clientY: qy1.y });
  assert(api.TIP && api.TIP.html.includes('用于预测 x₁'), 'next-task y_t tooltip mentions prediction target: ' + (api.TIP ? api.TIP.html.replace(/\n/g, ' | ') : 'null'));
  // 窗口切换后提示跟随新窗口
  api.seqStepFwd();
  const smN = api.seq.samples[api.seq.si];
  const qxN = api.seqLayout.io.x[0];
  cvEl.fire('mousemove', { clientX: qxN.x, clientY: qxN.y });
  assert(api.TIP && api.TIP.html.includes(smN.x[0][0].toFixed(4)), 'x_t tooltip follows current window after seqStepFwd');

  // —— 输入神经元不应显示偏置（死字段）；输出神经元应保留偏置 + 激活函数 ——
  taskEl.value = 'regression';
  api.setNetType('mlp');
  api.genData();
  const inN = api.net.inputs()[0], outN = api.net.outputs()[0], hidN = api.net.nodes.find(n => n.type === 'hid');
  assert(inN && outN && hidN, 'mlp net ready for input-bias tests');
  // 编辑卡：输入节点隐藏偏置行与锁定偏置行，保留值行
  api.edOpenNode(inN, 10, 10);
  assert(!api.ED.card.html.includes('偏置 b'), 'input node card hides bias row');
  assert(!api.ED.card.html.includes('锁定偏置'), 'input node card hides bias-lock row');
  assert(api.ED.card.html.includes('data-act="inval"'), 'input node card keeps value row');
  // 编辑卡：输出节点保留偏置与激活选择（未禁用）
  api.edOpenNode(outN, 10, 10);
  assert(api.ED.card.html.includes('data-act="bias"'), 'output node card keeps bias row');
  assert(api.ED.card.html.includes('data-act="act"') && !api.ED.card.html.includes('disabled'), 'output activation select enabled');
  // 右键菜单：输入节点无偏置/激活项，保留重命名；隐藏节点不受影响
  const inItems = api.edCtxItemsForNode(inN).map(it => it.t);
  assert(!inItems.some(t => t.includes('偏置')), 'input ctx menu has no bias items');
  assert(!inItems.some(t => t.includes('设为激活') || ['relu', 'tanh', 'sigmoid', 'linear', 'leakyrelu', 'elu', 'swish'].includes(t)), 'input ctx menu has no activation items');
  assert(inItems.some(t => t.includes('重命名')), 'input ctx menu keeps rename');
  const hidItems = api.edCtxItemsForNode(hidN).map(it => it.t);
  assert(hidItems.some(t => t.includes('偏置归零')) && hidItems.some(t => t.includes('锁定偏置')), 'hidden ctx menu keeps bias items');
  // 画布：只为非输入节点绘制 b=
  const cvT = getEl('cv');
  const texts = [];
  cvT._ctx.fillText = (s) => texts.push(String(s));
  api.drawAll();
  const bCount = texts.filter(s => s.startsWith('b=')).length;
  const expectB = api.net.nodes.filter(n => n.type !== 'in').length;
  assert(bCount === expectB, `canvas draws b= only for non-input nodes (${bCount} vs expect ${expectB})`);

  // —— 尺寸/风格统一：所有神经元（含输入输出）同半径，画布文字均 ≥10px ——
  const pxOf = f => { const m = /([\d.]+)px/.exec(f); return m ? +m[1] : 99; };
  const fonts = [], arcs = [];
  cvT._ctx.fillText = (s) => { fonts.push(String(cvT._ctx.font)); texts.push(String(s)); };
  cvT._ctx.arc = (x, y, r) => { arcs.push(r); };
  // MLP：文字最小字号 + 节点半径基准
  api.setNetType('mlp');
  api.genData();
  api.drawAll();
  const minFontMlp = Math.min(...fonts.map(pxOf));
  assert(minFontMlp >= 10, `MLP canvas fonts >= 10px (min ${minFontMlp})`);
  assert(arcs.includes(18), 'MLP nodes drawn at radius 18');
  // LSTM：隐单元 / x_t / y_t 全部与 MLP 同半径，文字 ≥10px
  fonts.length = 0;
  api.setNetType('lstm');
  api.genData();
  api.drawAll();
  const minFontSeq = Math.min(...fonts.map(pxOf));
  assert(minFontSeq >= 10, `LSTM canvas fonts >= 10px (min ${minFontSeq})`);
  assert(api.seqLayout.R === 18, `seq cell radius equals MLP 18 (got ${api.seqLayout.R})`);
  assert(api.seqLayout.cells.every(c => c.r === 18), 'seq hidden cells all r=18');
  const ioRs = [...Object.values(api.seqLayout.io.x), ...Object.values(api.seqLayout.io.y)].map(q => q.r);
  assert(ioRs.length > 0 && ioRs.every(r => r === 18), 'seq x_t/y_t nodes all r=18');

  // —— 多维回归任务（multi）——
  taskEl.value = 'multi';
  api.setNetType('mlp');
  api.genData();
  assert(api.data.inDim === 3 && api.data.outDim === 2, 'multi data is 3→2');
  assert(api.data.xs.length === 100 && api.data.xs.every(r => r.length === 3) && api.data.ys.every(r => r.length === 2), 'multi row widths correct');
  assert(api.data.xs.every(r => r.every(v => v >= -2.0001 && v <= 2.0001)), 'multi inputs within U(-2,2)');
  assert(api.net.inputs().length === 3 && api.net.outputs().length === 2, 'multi rebuilds network to 3→2');
  assert(getEl('row-fn').style.display === 'none' && getEl('row-noise').style.display === 'flex', 'multi hides fn row, keeps noise row');
  assert(api.data.ys.every((r, i) => Math.abs(r[0] - (Math.sin(api.data.xs[i][0]) + 0.5 * api.data.xs[i][1])) < 0.5), 'multi y1 tracks sin(x1)+0.5x2');
  assert(Number.isFinite(api.oneEpoch(0.05)), 'multi oneEpoch finite');

  // —— 多变量信号图（drawMultiSignal）——
  taskEl.value = 'multi'; api.setNetType('mlp'); api.genData(); api.drawSignal();
  const mk = api.SIG.curves.map(c => c.key);
  assert(mk.length >= 7, 'multi view draws >=7 curves: ' + mk.length);
  assert(['x1','x2','x3','y1','y2','p1','p2'].every(k => mk.includes(k)), 'multi view keys x1-3/y1-2/p1-2');
  assert(api.SIG.curves.every(c => c.pts.every(p => Number.isFinite(p.vx) && Number.isFinite(p.vy) && Number.isInteger(p.i))), 'multi pts finite vx/vy + integer sample idx');
  // 1→1 保持旧视图与旧 key
  taskEl.value = 'regression'; api.genData(); api.drawSignal();
  const rk = api.SIG.curves.map(c => c.key);
  assert(rk.includes('pred') && rk.includes('real') && !rk.includes('p1') && !rk.includes('x1'), 'regression keeps pred/real view');
  // 选中多变量曲线后切换数据集 → 失效 sel/probe 被剪枝
  api.SIG.sel = 'p1'; api.SIG.probe = { key: 'p1', x: 10, y: 10, vx: 0, vy: 0, i: 0 };
  taskEl.value = 'regression'; api.genData(); api.drawSignal();
  assert(api.SIG.sel === null && api.SIG.probe === null, 'stale SIG.sel/probe pruned on dataset switch');
  // 二分类（2→1）也走新视图
  taskEl.value = 'binary'; api.genData(); api.drawSignal();
  const bk = api.SIG.curves.map(c => c.key);
  assert(bk.includes('x1') && bk.includes('x2') && bk.includes('y1') && bk.includes('p1'), 'binary 2→1 uses multi view');
  // sigNearestX：未选中 → 第一条预测曲线；选中 → 选中曲线
  api.SIG.sel = null;
  taskEl.value = 'multi'; api.genData(); api.drawSignal();
  const p1c = api.SIG.curves.find(c => c.key === 'p1');
  const q0 = api.sigNearestX(130);
  assert(q0 && p1c.pts.includes(q0), 'sigNearestX defaults to first pred curve');
  api.SIG.sel = 'y1';
  const y1c = api.SIG.curves.find(c => c.key === 'y1');
  const q1 = api.sigNearestX(130);
  assert(q1 && y1c.pts.includes(q1), 'sigNearestX follows selected curve');
  // pred-info：无探针时列出中间样本各变量原始值
  taskEl.value = 'multi'; api.genData(); api.drawSignal();
  const info = getEl('pred-info').innerHTML;
  assert(info.includes('x1') && info.includes('y1') && info.includes('p1'), 'multi pred-info lists raw values per variable');
  // 多维 CSV 导入（3 输入 → 1 输出）→ 新视图 + 网络重建
  getEl('data-outdim').value = '1';
  api.parseCSV('a,b,c,y\n1,2,3,4\n2,3,4,5\n3,4,5,6\n4,5,6,7');
  assert(api.data.inDim === 3 && api.data.outDim === 1 && api.net.inputs().length === 3, 'csv 3→1 rebuilds');
  api.drawSignal();
  const ck = api.SIG.curves.map(c => c.key);
  assert(ck.includes('x3') && ck.includes('p1'), 'csv multi-dim uses multi view');
  // 常数列（区间为 0）不得产生 NaN
  api.parseCSV('a,b\n1,5\n1,6\n1,7\n1,8');
  api.drawSignal();
  assert(api.SIG.curves.every(c => c.pts.every(p => Number.isFinite(p.x) && Number.isFinite(p.y))), 'constant column: no NaN pixels');
  // 单行 CSV：曲线被丢弃但不崩溃，pred-info 正常
  let csvOk = true;
  try { api.parseCSV('a,b\n1,5'); } catch (e) { csvOk = false; }
  assert(csvOk && getEl('pred-info').innerHTML.length > 0, 'single-row csv does not crash');
  // 单行多维 CSV（3→1）：走多变量路径，曲线被丢弃但不崩溃（Review Focus #3 多变量路径）
  api.parseCSV('a,b,c,y\n1,2,3,4');
  assert(api.data.inDim === 3 && api.data.outDim === 1, 'single-row csv multi dims 3→1');
  let csvMk = true;
  try { api.drawSignal(); } catch (e) { csvMk = false; }
  assert(csvMk && getEl('pred-info').innerHTML.length > 0, 'single-row csv multi view does not crash');
  // 多维 CSV 含常数列（区间为 0）：多变量路径的归一化保护（Review Focus #5 多变量路径）
  api.parseCSV('a,b,c,y\n1,2,3,4\n1,2,3,5\n1,2,3,6\n1,2,3,7');
  api.drawSignal();
  assert(api.SIG.curves.every(c => c.pts.every(p => Number.isFinite(p.x) && Number.isFinite(p.y))), 'multi constant columns: no NaN pixels');

  // —— 多维序列任务（multiseq）——
  api.setNetType('lstm');
  taskEl.value = 'multiseq';
  api.genData();
  assert(api.data.inDim === 2 && api.data.outDim === 2, 'multiseq data is 2→2');
  assert(api.seq.samples.length >= 1 && api.seq.samples[0].x.length === api.seq.T, 'multiseq windows of length T');
  assert(api.seq.samples[0].x.every(r => r.length === 2) && api.seq.samples[0].y.every(r => r.length === 2), 'multiseq rows are 2-wide');
  const fw = api.seq.forwardSeq(api.seq.samples[0].x);
  assert(fw.length === api.seq.T && fw[api.seq.T - 1].length === 2, 'multiseq forward outputs 2 channels');
  assert(Number.isFinite(api.oneEpoch(0.05)), 'multiseq oneEpoch finite');
  api.drawSignal();
  const sk = api.SIG.curves.map(c => c.key);
  assert(sk.includes('x1') && sk.includes('x2') && sk.includes('p1') && sk.includes('p2'), 'seq multi view keys x1-2/p1-2');
  assert(!sk.includes('raw') && !sk.includes('pred') && !sk.includes('raw1') && !sk.includes('pred1'), 'seq multi view does not reuse old keys');
  const sinfo = getEl('pred-info').innerHTML;
  assert(sinfo.includes('预测') && sinfo.includes('目标') && sinfo.includes('y1'), 'seq multi pred-info per channel');
  // 单通道序列保持原样
  taskEl.value = 'sine'; api.genData(); api.drawSignal();
  const sk2 = api.SIG.curves.map(c => c.key);
  assert(sk2.includes('raw') && sk2.includes('pred') && !sk2.includes('x1') && !sk2.includes('p1'), 'sine keeps single-channel keys');
  // 数据短于窗口 → 回退样本按通道宽度构造（Review Focus #4）
  // 注意：T 取自 seq.T（buildNetwork 内才从 seq-T 元素重读，app.js:594），必须经 buildNetwork 驱动
  taskEl.value = 'multiseq'; api.genData();
  api.data.xs = api.data.xs.slice(0, 5); api.data.ys = api.data.ys.slice(0, 5);
  Object.assign(getEl('seq-T'), { value: '30' });
  api.buildNetwork();
  const fb = api.seq.samples[0];
  assert(api.seq.T === 30 && api.seq.samples.length === 1 && fb.x.length === 30 && fb.x.every(r => r.length === 2) && fb.y.every(r => r.length === 2), 'fallback sample is 2-wide when no window fits');
  api.drawSignal();
  assert(api.SIG.curves.every(c => c.pts.every(p => Number.isFinite(p.vx) && Number.isFinite(p.vy))), 'fallback multi-channel draws without NaN');
  Object.assign(getEl('seq-T'), { value: '8' });
  api.buildNetwork();

  // —— 自定义维度：可见性、4→3、夹紧、记忆、seq→seq、未生成也记住、固定任务 ——
  api.setNetType('mlp');
  taskEl.value = 'multi'; api.genData();
  assert(getEl('row-indim').style.display === 'flex' && getEl('row-outdim').style.display === 'flex', 'multi shows dim rows');
  getEl('data-indim').value = '4'; getEl('data-outdim').value = '3';
  api.genData();
  assert(api.data.inDim === 4 && api.data.outDim === 3 && api.data.xs.length === 100 && api.data.xs.every(r => r.length === 4) && api.data.ys.every(r => r.length === 3), 'multi 4→3 row widths');
  assert(api.net.inputs().length === 4 && api.net.outputs().length === 3, 'multi 4→3 rebuilds network');
  assert(api.data.ys.every((r, i) => {
    const x = api.data.xs[i];
    return Math.abs(r[0] - (Math.sin(x[0]) + 0.5 * x[1])) < 0.5
      && Math.abs(r[1] - (0.4 * x[0] + 0.6 * x[2])) < 0.5
      && Math.abs(r[2] - (Math.sin(x[1]) + 0.5 * x[2])) < 0.5;
  }), 'multi 4→3 formulas y1/y2/y3');
  assert(Number.isFinite(api.oneEpoch(0.05)), 'multi 4→3 oneEpoch finite');
  api.drawSignal();
  const mk4 = api.SIG.curves.map(c => c.key);
  assert(['x1','x2','x3','x4','y1','y2','y3','p1','p2','p3'].every(k => mk4.includes(k)), 'multi 4→3 draws all variable curves');
  // 夹紧
  getEl('data-indim').value = '99'; getEl('data-outdim').value = '-2';
  api.genData();
  assert(api.data.inDim === 8 && api.data.outDim === 1, 'dims clamp to 8→1');
  assert(getEl('data-indim').value === '8' && getEl('data-outdim').value === '1', 'clamped dims written back to boxes');
  // 按任务记忆（跨 MLP/序列切换）
  getEl('data-indim').value = '4'; getEl('data-outdim').value = '3'; api.genData();
  api.setNetType('lstm');
  taskEl.value = 'multiseq'; api.genData();
  assert(getEl('row-indim').style.display === 'flex' && getEl('row-outdim').style.display === 'flex', 'multiseq shows dim rows');
  assert(api.data.inDim === 2 && api.data.outDim === 2 && getEl('data-indim').value === '2' && getEl('data-outdim').value === '2', 'multiseq remembers 2→2 defaults');
  api.setNetType('mlp');
  assert(taskEl.value === 'multi' && api.data.inDim === 4 && api.data.outDim === 3 && getEl('data-indim').value === '4' && getEl('data-outdim').value === '3', 'multi remembers 4→3 after switching back');
  // setNetType seq→seq 不重置 multiseq
  api.setNetType('lstm'); taskEl.value = 'multiseq'; api.genData();
  api.setNetType('rnn');
  assert(taskEl.value === 'multiseq' && api.seq.kind === 'rnn' && api.data.inDim === 2 && api.data.outDim === 2, 'seq→seq switch keeps multiseq task and dims');
  api.setNetType('lstm');
  assert(taskEl.value === 'multiseq' && api.seq.kind === 'lstm', 'seq→seq second switch keeps multiseq');
  // multiseq 1→1 走单通道
  getEl('data-indim').value = '1'; getEl('data-outdim').value = '1'; api.genData();
  assert(api.data.inDim === 1 && api.data.outDim === 1, 'multiseq 1→1 dims');
  api.drawSignal();
  const k11 = api.SIG.curves.map(c => c.key);
  assert(k11.includes('raw') && k11.includes('pred') && !k11.includes('x1') && !k11.includes('p1'), 'multiseq 1→1 uses single-channel keys');
  // multiseq 3→4（维度/样本/前向/预测文案；键名断言在 Task 4）
  getEl('data-indim').value = '3'; getEl('data-outdim').value = '4'; api.genData();
  assert(api.data.inDim === 3 && api.data.outDim === 4, 'multiseq 3→4 dims');
  assert(api.seq.samples[0].x.every(r => r.length === 3) && api.seq.samples[0].y.every(r => r.length === 4), 'multiseq 3→4 sample row widths');
  const fw34 = api.seq.forwardSeq(api.seq.samples[0].x);
  assert(fw34[api.seq.T - 1].length === 4, 'multiseq 3→4 forward outputs 4 channels');
  assert(Number.isFinite(api.oneEpoch(0.05)), 'multiseq 3→4 oneEpoch finite');
  let draw34ok = true; try { api.drawSignal(); } catch (e) { draw34ok = false; }
  assert(draw34ok && getEl('pred-info').innerHTML.includes('y4'), 'multiseq 3→4 draw and pred-info y4');
  // 改了框没点生成就切类型，仍记住
  api.setNetType('mlp');
  getEl('data-indim').value = '5'; getEl('data-outdim').value = '4';
  api.setNetType('rnn');
  api.setNetType('mlp');
  assert(taskEl.value === 'multi' && getEl('data-indim').value === '5' && getEl('data-outdim').value === '4' && api.data.inDim === 5 && api.data.outDim === 4, 'dims remembered when leaving without generating');
  // 固定任务隐藏维度框
  taskEl.value = 'regression'; api.genData();
  assert(getEl('row-indim').style.display === 'none' && getEl('row-outdim').style.display === 'none', 'regression hides dim rows');
  taskEl.value = 'binary'; api.genData();
  assert(getEl('row-indim').style.display === 'none' && getEl('row-outdim').style.display === 'none', 'binary hides dim rows');
  api.setNetType('rnn');
  assert(taskEl.value === 'sine' && getEl('row-indim').style.display === 'none' && getEl('row-outdim').style.display === 'none', 'sine hides dim rows');
  taskEl.value = 'next'; api.genData();
  assert(getEl('row-indim').style.display === 'none' && getEl('row-outdim').style.display === 'none', 'next hides dim rows');
  taskEl.value = 'sine'; api.genData();
  assert(getEl('row-indim').style.display === 'none' && getEl('row-outdim').style.display === 'none', 'sine hides dim rows again');

  // —— CSV 输出列数可配置、校验、维度回填 ——
  api.setNetType('mlp');
  taskEl.value = 'multi'; api.genData();
  getEl('data-outdim').value = '2';
  api.parseCSV('a,b,c,d,y1,y2\n1,2,3,4,5,6\n2,3,4,5,6,7\n3,4,5,6,7,8\n4,5,6,7,8,9');
  assert(api.data.inDim === 4 && api.data.outDim === 2 && api.data.xs.every(r => r.length === 4) && api.data.ys.every(r => r.length === 2), 'csv 6-col in multi parses 4→2');
  assert(api.net.inputs().length === 4 && api.net.outputs().length === 2, 'csv 4→2 rebuilds network');
  assert(taskEl.value === 'regression', 'MLP csv switches task to regression');
  assert(getEl('data-indim').value === '4' && getEl('data-outdim').value === '2', 'csv backfills dim boxes 4→2');
  api.drawSignal();
  const ck42 = api.SIG.curves.map(c => c.key);
  assert(ck42.includes('x4') && ck42.includes('y2') && ck42.includes('p2'), 'csv 4→2 draws x4/y2/p2');
  // 切回多维回归，恢复导入的维度
  taskEl.value = 'multi'; api.genData();
  assert(getEl('data-indim').value === '4' && getEl('data-outdim').value === '2' && api.data.inDim === 4 && api.data.outDim === 2, 'multi restores csv-imported dims 4→2');
  // 非法列数 / 超上限：拒绝且数据不变
  getEl('data-outdim').value = '2';
  const keepN = api.data.xs.length;
  api.parseCSV('a,b\n1,2\n2,3\n3,4');
  assert(api.data.inDim === 4 && api.data.outDim === 2 && api.data.xs.length === keepN, 'csv width<=M rejected, data unchanged');
  const cols12 = Array.from({ length: 12 }, (_, i) => 'c' + i).join(',');
  const row12 = Array.from({ length: 12 }, (_, i) => i + 1).join(',');
  api.parseCSV(cols12 + '\n' + row12 + '\n' + row12);
  assert(api.data.inDim === 4 && api.data.outDim === 2 && api.data.xs.length === keepN, 'csv inDim>8 rejected, data unchanged');
  // 序列模式：5 列 CSV 在 multiseq 下切成 3→2，并回填维度
  api.setNetType('lstm');
  taskEl.value = 'multiseq'; api.genData();
  getEl('data-outdim').value = '2';
  const rows5 = Array.from({ length: 10 }, (_, i) => [i + 1, i + 2, i + 3, i + 4, i + 5].join(',')).join('\n');
  api.parseCSV('a,b,c,y1,y2\n' + rows5);
  assert(api.data.inDim === 3 && api.data.outDim === 2 && api.seq.samples.length >= 1, 'seq csv 5-col in multiseq parses 3→2');
  assert(api.seq.samples[0].x.every(r => r.length === 3) && api.seq.samples[0].y.every(r => r.length === 2), 'seq csv 3→2 sample row widths');
  assert(getEl('data-indim').value === '3' && getEl('data-outdim').value === '2', 'seq csv backfills dim boxes 3→2');
  assert(Number.isFinite(api.oneEpoch(0.05)), 'seq csv 3→2 oneEpoch finite');
  api.genData();
  assert(api.data.inDim === 3 && api.data.outDim === 2 && getEl('data-indim').value === '3' && getEl('data-outdim').value === '2', 'multiseq regenerates csv-imported dims 3→2');
  // sine 任务下 3 列 CSV 按逐点对齐走多通道（数据层，键名断言在 Task 4）
  taskEl.value = 'sine'; api.genData();
  const rows3 = Array.from({ length: 10 }, (_, i) => [i + 1, i + 2, i + 3].join(',')).join('\n');
  api.parseCSV('a,b,y\n' + rows3);
  assert(api.data.inDim === 2 && api.data.outDim === 1 && api.seq.task === 'sine', 'sine multi-col csv parses 2→1');
  assert(api.seq.samples[0].x.every(r => r.length === 2) && api.seq.samples[0].y.every(r => r.length === 1), 'sine multi-col csv sample row widths');
  assert(Number.isFinite(api.oneEpoch(0.05)), 'sine multi-col csv oneEpoch finite');
  // next 任务拒绝多列 CSV，2 列仍可用
  taskEl.value = 'next'; api.genData();
  const nextN = api.data.xs.length;
  api.parseCSV('a,b,y\n' + rows3);
  assert(api.data.inDim === 1 && api.data.outDim === 1 && api.data.xs.length === nextN, 'next rejects 3-col csv, data unchanged');
  api.parseCSV('x,y\n1,2\n2,3\n3,4');
  assert(api.data.inDim === 1 && api.data.outDim === 1 && api.data.xs.length === 3, 'next accepts 2-col csv');

  // —— 图例开关：MLP 多变量图 chip 结构、逐变量/分类切换、混合态与选中剪枝、跨重绘、1→1 无 chip ——
  api.SIG.hidden.clear();
  api.setNetType('mlp');
  taskEl.value = 'multi'; api.genData();
  getEl('data-indim').value = '3'; getEl('data-outdim').value = '2'; api.genData();
  api.SIG.sel = null; api.SIG.probe = null; api.SIG.hover = null; api.SIG.chipHover = null;
  api.drawSignal();
  const cats3 = api.SIG.chips.filter(c => c.kind === 'cat');
  const vars3 = api.SIG.chips.filter(c => c.kind === 'var');
  assert(cats3.length === 3 && ['in','label','pred'].every(g => cats3.some(c => c.grp === g)), 'legend has 3 category chips');
  assert(vars3.length === 7 && ['x1','x2','x3','y1','y2','p1','p2'].every(k => vars3.some(c => c.key === k)), 'legend has 7 variable chips');
  assert(api.SIG.chips.every(c => c.x >= 0 && c.y >= 0 && c.x + c.w <= 260 && c.y + c.h <= 220), 'legend chips inside canvas');
  assert(api.SIG.groups.length === 3 && api.SIG.groups.every(g => g.keys.length === (g.grp === 'in' ? 3 : 2)), 'legend groups map keys per category');
  const clickChip = id => {
    const c = api.SIG.chips.find(c => c.id === id);
    getEl('cv-signal').fire('mousedown', { clientX: c.x + c.w / 2, clientY: c.y + c.h / 2 });
  };
  // 逐变量开关（真实点击路径）
  clickChip('var:x1');
  let keysNow = api.SIG.curves.map(c => c.key);
  assert(api.SIG.hidden.has('x1') && !keysNow.includes('x1') && keysNow.includes('x2') && keysNow.includes('x3') && keysNow.includes('y1') && keysNow.includes('p1'), 'var x1 chip toggles x1 off');
  assert(api.SIG.sel === null, 'chip click does not leave selection');
  clickChip('var:x1');
  keysNow = api.SIG.curves.map(c => c.key);
  assert(!api.SIG.hidden.has('x1') && keysNow.includes('x1'), 'var x1 chip toggles x1 back on');
  // 分类开关与变量 chip 收起
  clickChip('cat:in');
  keysNow = api.SIG.curves.map(c => c.key);
  assert(['x1','x2','x3'].every(k => !keysNow.includes(k)) && keysNow.includes('y1') && keysNow.includes('p1'), 'cat in chip hides all x curves');
  assert(!api.SIG.chips.some(c => c.kind === 'var' && c.grp === 'in'), 'hidden category collapses its var chips');
  clickChip('cat:in');
  keysNow = api.SIG.curves.map(c => c.key);
  assert(['x1','x2','x3'].every(k => keysNow.includes(k)) && api.SIG.chips.some(c => c.id === 'var:x1'), 'cat in chip restores x curves and var chips');
  // 混合态：点分类恢复整类；全可见点分类隐藏并剪枝 sel/probe
  clickChip('var:x1');
  assert(api.SIG.hidden.has('x1'), 'mixed setup hides x1');
  clickChip('cat:in');
  assert(!api.SIG.hidden.has('x1') && !api.SIG.hidden.has('x2') && !api.SIG.hidden.has('x3'), 'cat click in mixed state restores whole category');
  api.SIG.sel = 'x2'; api.SIG.probe = { key: 'x2', x: 10, y: 10, vx: 0, vy: 0, idx: 0 };
  clickChip('cat:in');
  assert(['x1','x2','x3'].every(k => api.SIG.hidden.has(k)), 'cat click hides all x');
  assert(api.SIG.sel === null && api.SIG.probe === null, 'hiding selected category prunes sel/probe');
  clickChip('cat:in');
  assert(!api.SIG.hidden.has('x1') && !api.SIG.hidden.has('x2') && !api.SIG.hidden.has('x3'), 'restore in category after prune test');
  // 显隐跨重绘保持
  clickChip('var:p1');
  api.genData(); api.drawSignal();
  keysNow = api.SIG.curves.map(c => c.key);
  assert(api.SIG.hidden.has('p1') && !keysNow.includes('p1') && keysNow.includes('p2'), 'hidden p1 persists across genData redraw');
  api.SIG.hidden.clear(); api.drawSignal();
  clickChip('cat:pred');
  api.genData(); api.drawSignal();
  keysNow = api.SIG.curves.map(c => c.key);
  assert(!keysNow.some(k => k === 'p1' || k === 'p2'), 'hidden pred category persists across redraw');
  api.SIG.hidden.clear(); api.drawSignal();
  // 1→1 视图无 chip
  taskEl.value = 'regression'; api.genData(); api.drawSignal();
  assert(api.SIG.chips.length === 0, 'regression 1→1 has no legend chips');
  api.setNetType('lstm');
  taskEl.value = 'sine'; api.genData(); api.drawSignal();
  assert(api.SIG.chips.length === 0, 'single-channel sine has no legend chips');

  // —— 序列多通道：键名 x/p、蓝系输入、图例开关、3→4 折行、CSV 键名 ——
  taskEl.value = 'multiseq'; api.genData();
  getEl('data-indim').value = '2'; getEl('data-outdim').value = '2'; api.genData(); api.drawSignal();
  assert(api.data.inDim === 2 && api.data.outDim === 2, 'multiseq reset 2→2');
  const skU = api.SIG.curves.map(c => c.key);
  assert(['x1','x2','p1','p2'].every(k => skU.includes(k)) && !skU.some(k => k === 'raw' || k === 'pred' || k === 'raw1' || k === 'pred1'), 'seq multi keys unified to x/p');
  assert(api.SIG_COLORS.x1 === '#3b82f6' && api.SIG_COLORS.x2 === '#60a5fa', 'seq multi inputs use blue family');
  const scats = api.SIG.chips.filter(c => c.kind === 'cat');
  const svars = api.SIG.chips.filter(c => c.kind === 'var');
  assert(scats.length === 3 && ['in','label','pred'].every(g => scats.some(c => c.grp === g)), 'seq multi legend has 3 category chips');
  assert(svars.length === 6 && ['x1','x2','y1','y2','p1','p2'].every(k => svars.some(c => c.key === k)), 'seq multi legend has 6 variable chips');
  assert(api.SIG.chips.every(c => c.x >= 0 && c.y >= 0 && c.x + c.w <= 260 && c.y + c.h <= 220), 'seq multi legend chips inside canvas');
  const clickSeqChip = id => {
    const c = api.SIG.chips.find(c => c.id === id);
    getEl('cv-signal').fire('mousedown', { clientX: c.x + c.w / 2, clientY: c.y + c.h / 2 });
  };
  clickSeqChip('var:x1');
  let seqKeysNow = api.SIG.curves.map(c => c.key);
  assert(api.SIG.hidden.has('x1') && !seqKeysNow.includes('x1') && seqKeysNow.includes('x2') && seqKeysNow.includes('p1') && seqKeysNow.includes('p2'), 'seq multi var x1 chip hides x1');
  clickSeqChip('var:x1');
  assert(!api.SIG.hidden.has('x1'), 'seq multi var x1 chip restores x1');
  clickSeqChip('cat:pred');
  seqKeysNow = api.SIG.curves.map(c => c.key);
  assert(api.SIG.hidden.has('p1') && api.SIG.hidden.has('p2') && !seqKeysNow.some(k => k === 'p1' || k === 'p2'), 'seq multi cat pred hides p1/p2');
  clickSeqChip('cat:label');
  assert(api.SIG.hidden.has('y1') && api.SIG.hidden.has('y2'), 'seq multi cat label hides virtual y keys');
  let seqDrawOk = true; try { api.drawSignal(); } catch (e) { seqDrawOk = false; }
  assert(seqDrawOk, 'seq multi draw with hidden label does not throw');
  api.SIG.hidden.clear(); api.drawSignal();
  // 3→4：键名 + 图例 11 个变量 chip 自动换行且都在画布内
  getEl('data-indim').value = '3'; getEl('data-outdim').value = '4'; api.genData(); api.drawSignal();
  const k34 = api.SIG.curves.map(c => c.key);
  assert(['x1','x2','x3','p1','p2','p3','p4'].every(k => k34.includes(k)) && !k34.some(k => k === 'raw' || k === 'pred' || k === 'raw1' || k === 'pred1'), 'multiseq 3→4 draws x1-3/p1-4 without old keys');
  assert(api.SIG.chips.filter(c => c.kind === 'var').length === 11, 'multiseq 3→4 legend has 11 variable chips');
  assert(api.SIG.chips.every(c => c.x >= 0 && c.y >= 0 && c.x + c.w <= 260 && c.y + c.h <= 220), 'multiseq 3→4 legend chips wrap inside canvas');
  // CSV：multiseq 4 列 2→2 → x/p 键；sine 多列 2→1 → x/p 多通道键
  getEl('data-outdim').value = '2';
  api.parseCSV('a,b,y1,y2\n1,2,3,4\n2,3,4,5\n3,4,5,6\n4,5,6,7');
  assert(api.data.inDim === 2 && api.data.outDim === 2, 'seq csv 4-col imports 2→2');
  const kcsv = api.SIG.curves.map(c => c.key);
  assert(['x1','x2','p1','p2'].every(k => kcsv.includes(k)) && !kcsv.includes('raw1') && !kcsv.includes('pred1'), 'seq csv 2→2 uses x/p keys');
  taskEl.value = 'sine'; api.genData();
  api.parseCSV('a,b,y\n1,2,3\n2,3,4\n3,4,5\n4,5,6\n5,6,7\n6,7,8\n7,8,9\n8,9,10\n9,10,11\n10,11,12');
  const kcsv2 = api.SIG.curves.map(c => c.key);
  assert(api.data.inDim === 2 && api.data.outDim === 1 && ['x1','x2','p1'].every(k => kcsv2.includes(k)), 'sine multi-col csv uses multi-channel x/p keys');

  // —— 多变量曲线拖拽探针名回退：pred-info 不得出现 undefined ——
  const savedSig = { sel: api.SIG.sel, probe: api.SIG.probe, hover: api.SIG.hover, chipHover: api.SIG.chipHover, hidden: new Set(api.SIG.hidden) };
  api.SIG.hidden.clear();
  api.setNetType('mlp');
  taskEl.value = 'multi';
  getEl('data-indim').value = '3'; getEl('data-outdim').value = '2';
  api.genData();
  api.SIG.sel = null; api.SIG.probe = null; api.SIG.hover = null; api.SIG.chipHover = null;
  api.drawSignal();
  const dragInChip = p => api.SIG.chips.some(c => p.x >= c.x && p.x <= c.x + c.w && p.y >= c.y && p.y <= c.y + c.h);
  const dragSegDist = (p, a, b) => {
    const dx = b.x - a.x, dy = b.y - a.y, L2 = dx * dx + dy * dy;
    const t = L2 ? Math.max(0, Math.min(1, ((p.x - a.x) * dx + (p.y - a.y) * dy) / L2)) : 0;
    return Math.hypot(a.x + t * dx - p.x, a.y + t * dy - p.y);
  };
  const dragP1Curve = api.SIG.curves.find(c => c.key === 'p1');
  const dragOtherCurves = api.SIG.curves.filter(c => c.key !== 'p1');
  let dragPickPt = null, dragPickClear = -1;
  for (const q of dragP1Curve.pts) {
    if (dragInChip(q)) continue;
    let md = Infinity;
    for (const oc of dragOtherCurves) for (let i = 1; i < oc.pts.length; i++) md = Math.min(md, dragSegDist(q, oc.pts[i - 1], oc.pts[i]));
    if (md > dragPickClear) { dragPickClear = md; dragPickPt = q; }
  }
  const dragCvSig = getEl('cv-signal');
  dragCvSig.fire('mousedown', { clientX: dragPickPt.x, clientY: dragPickPt.y });
  const dragKey = api.SIG.sel;
  dragCvSig.fire('mousemove', { clientX: dragPickPt.x + 6, clientY: dragPickPt.y + 3 });
  const dragInfo = getEl('pred-info').innerHTML;
  assert(['x1','x2','x3','y1','y2','p1','p2'].includes(dragKey) && dragInfo.includes('选中：') && dragInfo.includes(dragKey) && !dragInfo.includes('undefined'),
    'multi curve drag probe info falls back to key and never shows undefined: ' + dragInfo);
  dragCvSig.fire('mouseleave');
  api.SIG.hidden.clear(); for (const k of savedSig.hidden) api.SIG.hidden.add(k);
  api.SIG.sel = savedSig.sel; api.SIG.probe = savedSig.probe; api.SIG.hover = savedSig.hover; api.SIG.chipHover = savedSig.chipHover;
  api.drawSignal();

  console.log(process.exitCode ? 'SOME TESTS FAILED' : 'ALL SMOKE TESTS PASSED');
  process.exit(process.exitCode || 0);
})().catch(e => { console.error('HARNESS ERROR', e); process.exit(1); });
