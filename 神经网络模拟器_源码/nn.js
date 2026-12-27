/* ================= 神经网络核心 =================
 * 支持：MLP(前馈，任意DAG) / RNN / LSTM / GRU
 * MLP 沿用节点+连边模型；RNN/LSTM/GRU 为序列模型（时间展开仅用于可视化与BPTT）
 */
const ACT = {
  sigmoid: { f: x => 1 / (1 + Math.exp(-x)), df: (y, z) => { const e = 1 / (1 + Math.exp(-z)); return e * (1 - e); }},
  tanh: { f: x => Math.tanh(x), df: (y, z) => { const e = Math.tanh(z); return 1 - e * e; }},
  relu: { f: x => x > 0 ? x : 0, df: (y, z) => z > 0 ? 1 : 0},
  linear: { f: x => x, df: y => 1 },
  leakyrelu: { f: x => x > 0 ? x : 0.01 * x, df: (y, z) => z > 0 ? 1 : 0.01},
  elu: { f: x => x > 0 ? x : (Math.exp(x) - 1), df: (y, z) => z > 0 ? 1 : Math.exp(z)},
  softplus: { f: x => Math.log(1 + Math.exp(x)), df: (y, z) => 1 / (1 + Math.exp(-z))},
  softsign: { f: x => x / (1 + Math.abs(x)), df: (y, z) => { const a = Math.abs(z); return 1 / ((1 + a) * (1 + a)); }},
  selu: { f: x => { const a = 1.0507, b = 1.7587; return x > 0 ? a * x : a * b * (Math.exp(x) - 1); }, df: (y, z) => z > 0 ? 1.0507 : 1.0507 * 1.7587 * Math.exp(z)},
  swish: { f: x => x / (1 + Math.exp(-x)), df: (y, z) => { const s = 1 / (1 + Math.exp(-z)); return s + z * s * (1 - s); }},
  hardtanh: { f: x => x > 1 ? 1 : x < -1 ? -1 : x, df: (y, z) => (z > -1 && z < 1) ? 1 : 0},
  step: { f: x => x >= 0 ? 1 : 0, df: () => 0 },
  gaussian: { f: x => Math.exp(-x * x), df: (y, z) => -2 * z * Math.exp(-z * z)}
};
const ACT_LIST = [...Object.keys(ACT), 'softmax'];   // softmax 不在 ACT 表内（单独处理），仅输出层可选，由编辑器过滤

function randn() {
  let u = 0, v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
function zeros(n) { return new Array(n).fill(0); }
function mat(r, c, fn) { const m = []; for (let i = 0; i < r; i++) { m.push([]); for (let j = 0; j < c; j++) m[i].push(fn(i, j)); } return m; }

/* =================== MLP（前馈，任意DAG） =================== */
class Net {
  constructor() {
    this.nodes = []; this.edges = []; this._id = 1;
    this.kind = 'mlp';
    this._g = null;                   // 拓扑序 + 邻接缓存，结构变化时清空
  }
  addNode(type, layer, act) {
    const n = { id: this._id++, layer, type, bias: 0, act: act || (type === 'out' ? 'linear' : 'sigmoid'), x: 0, y: 0, v: 0, z: 0, grad: 0,
                 label: '', lockBias: false, locked: false };
    this.nodes.push(n); this._g = null; return n;
  }
  removeNode(id) { this.nodes = this.nodes.filter(n => n.id !== id); this.edges = this.edges.filter(e => e.from !== id && e.to !== id); this._g = null; }
  connect(from, to) {
    const a = this.getNode(from), b = this.getNode(to);
    if (!a || !b || from === to) return null;
    if (a.type === 'out' || b.type === 'in') return null;     // 输出无出边，输入无入边
    if (this.edges.some(e => e.from === from && e.to === to)) return null;
    if (this.reaches(to, from)) return null;                  // 防止成环
    const e = { id: this._id++, from, to, w: randn() * 0.5, lockW: false }; this.edges.push(e); this._g = null; return e;
  }
  reaches(from, target) {
    const { outE } = this._graph();
    const stack = [from], seen = new Set();
    while (stack.length) {
      const id = stack.pop();
      if (id === target) return true;
      if (seen.has(id)) continue;
      seen.add(id);
      for (const e of outE[id] || []) stack.push(e.to);
    }
    return false;
  }
  removeEdge(id) { this.edges = this.edges.filter(e => e.id !== id); this._g = null; }
  getNode(id) { return this.nodes.find(n => n.id === id); }
  inputs() { return this.nodes.filter(n => n.type === 'in'); }
  outputs() { return this.nodes.filter(n => n.type === 'out'); }
  _graph() {
    if (this._g) return this._g;
    const byId = {}, inE = {}, outE = {};
    for (const n of this.nodes) { byId[n.id] = n; inE[n.id] = []; outE[n.id] = []; }
    for (const e of this.edges) if (inE[e.to] && outE[e.from]) { inE[e.to].push(e); outE[e.from].push(e); }
    // Kahn 拓扑排序，同层按 id 稳定排序
    const cmp = (a, b) => a.layer - b.layer || a.id - b.id;
    const indeg = {};
    for (const id in inE) indeg[id] = inE[id].length;
    const queue = this.nodes.filter(n => !indeg[n.id]).sort(cmp);
    const ord = [];
    while (queue.length) {
      const n = queue.shift(); ord.push(n);
      for (const e of outE[n.id]) if (--indeg[e.to] === 0) { queue.push(byId[e.to]); queue.sort(cmp); }
    }
    const order = ord.length === this.nodes.length ? ord : [...this.nodes].sort(cmp);
    return this._g = { byId, inE, outE, order };
  }
  order() { return this._graph().order; }
  resetWeights() { this.edges.forEach(e => { if (!e.lockW) e.w = randn() * 0.5; }); this.nodes.forEach(n => { if (!n.lockBias) n.bias = 0; }); this.clearAccum(); }

  forward(inputs) {
    const { byId, inE, order } = this._graph();
    const ins = this.inputs(), outs = this.outputs();
    ins.forEach((n, i) => { n.v = inputs[i] || 0; n.z = n.v; });
    for (const n of order) {
      if (n.type === 'in') continue;
      let s = n.bias;
      for (const e of inE[n.id]) s += byId[e.from].v * e.w;
      n.z = s;
      if (n.type === 'out' && n.act === 'softmax') { n.v = s; continue; }
      n.v = ACT[n.act].f(s);
    }
    if (this._isSoftmaxOut(outs)) {
      const mx = Math.max(...outs.map(o => o.z));
      const ex = outs.map(o => Math.exp(o.z - mx));
      const sum = ex.reduce((a, b) => a + b, 0);
      outs.forEach((o, i) => o.v = ex[i] / sum);
    }
    return outs.map(o => o.v);
  }

  _isSoftmaxOut(outs) {
    return outs.length >= 2 && outs.every(o => o.act === 'softmax');
  }
  _computeGrads(targets, lossType) {
    const { byId, outE, order } = this._graph();
    const outs = this.outputs();
    if (!outs.length) return 0;
    const isSm = this._isSoftmaxOut(outs);
    let loss = 0;
    if (isSm && lossType === 'ce') {
      outs.forEach((o, i) => { o.grad = o.v - (targets[i] || 0); });
      outs.forEach((o, i) => { if ((targets[i] || 0) > 0.5) loss -= Math.log(o.v + 1e-9); });
    } else if (isSm) {
      // MSE 经过 softmax：dL/dz_i = v_i * (g_i - Σ_j v_j g_j)
      const nOut = outs.length || 1;
      const g = outs.map((o, i) => (o.v - (targets[i] || 0)) / nOut);
      const dot = outs.reduce((s, o, i) => s + o.v * g[i], 0);
      outs.forEach((o, i) => { o.grad = o.v * (g[i] - dot); });
      outs.forEach((o, i) => { const d = o.v - (targets[i] || 0); loss += 0.5 * d * d; });
      loss /= nOut;
    } else {
      const nOut = outs.length || 1;
      outs.forEach((o, i) => {
        const d = o.v - (targets[i] || 0);
        // 混合/单输出时 softmax 节点实际按线性处理（见 forward）
        const df = o.act === 'softmax' ? 1 : ACT[o.act].df(o.v, o.z);
        o.grad = d / nOut * df;
        loss += 0.5 * d * d;
      });
      loss /= nOut;
    }
    for (let i = order.length - 1; i >= 0; i--) {
      const n = order[i];
      if (n.type === 'in' || n.type === 'out') continue;
      let s = 0;
      for (const e of outE[n.id]) s += byId[e.to].grad * e.w;
      n.grad = s * ACT[n.act].df(n.v, n.z);
    }
    return loss;
  }
  clearAccum() { this._gw = {}; this._gb = {}; }
  accumulateGrad(targets, lossType) {
    if (!this.outputs().length) return 0;
    this._gw = this._gw || {}; this._gb = this._gb || {};
    const loss = this._computeGrads(targets, lossType);
    const { byId } = this._graph();
    for (const e of this.edges) if (!e.lockW) this._gw[e.id] = (this._gw[e.id] || 0) + byId[e.from].v * byId[e.to].grad;
    for (const n of this.nodes) if (n.type !== 'in' && !n.lockBias) this._gb[n.id] = (this._gb[n.id] || 0) + n.grad;
    return loss;
  }
  applyAccumGrad(lr, count = 1) {
    const gw = this._gw || {}, gb = this._gb || {}, k = Math.max(1, count);
    for (const e of this.edges) if (!e.lockW && gw[e.id] != null) e.w -= lr * gw[e.id] / k;
    for (const n of this.nodes) if (n.type !== 'in' && !n.lockBias && gb[n.id] != null) n.bias -= lr * gb[n.id] / k;
    this.clearAccum();
  }

  buildFromArch(inDim, hiddenArr, outDim, act, outAct) {
    this.kind = 'mlp';
    this.nodes = []; this.edges = []; this._id = 1; this._g = null;
    for (let i = 0; i < inDim; i++) this.addNode('in', 0, 'linear');
    let layerIdx = 1;
    for (const h of hiddenArr) { for (let i = 0; i < h; i++) this.addNode('hid', layerIdx, act); layerIdx++; }
    for (let i = 0; i < outDim; i++) this.addNode('out', layerIdx, outAct);
    const byLayer = {};
    this.nodes.forEach(n => { (byLayer[n.layer] = byLayer[n.layer] || []).push(n); });
    const keys = Object.keys(byLayer).map(Number).sort((a, b) => a - b);
    for (let i = 0; i < keys.length - 1; i++) {
      const a = byLayer[keys[i]], b = byLayer[keys[i + 1]];
      for (const x of a) for (const y of b) this.connect(x.id, y.id);
    }
    return this;
  }
}

/* =================== 序列模型：RNN / LSTM / GRU ===================
 * 结构：输入 x(inDim) → 循环层(H个单元) → 输出(outDim, 线性)
 * 采用 BPTT 通过时间（整段窗口）
 */
class SeqNet {
  constructor(kind) {
    this.kind = kind;                 // 'rnn' | 'lstm' | 'gru'
    this.inDim = 1; this.H = 4; this.outDim = 1;
    this.T = 8;                       // 展开时间步（可视化/训练截断）
    this.h = null;                    // 当前隐状态
    this.cache = null;                // 最近一次前向的缓存（BPTT用）
    this.build(1, 4, 1);
  }
  initParams() {
    const H = this.H, D = this.inDim, O = this.outDim, k = kind => randn() * 0.5;
    const P = { H, D, O };
    // 输出层
    P.Wy = mat(O, H, k); P.by = zeros(O);
    if (this.kind === 'rnn') {
      P.Wx = mat(H, D, k); P.Wh = mat(H, H, k); P.bh = zeros(H);
    } else if (this.kind === 'lstm') {
      // 4 门：i,f,g,o  每个门 Wx(D→H), Wh(H→H), b
      P.Wx = {}; P.Wh = {}; P.b = {};
      for (const g of ['i', 'f', 'g', 'o']) { P.Wx[g] = mat(H, D, k); P.Wh[g] = mat(H, H, k); P.b[g] = zeros(H); }
    } else if (this.kind === 'gru') {
      // 3 门：z(update) r(reset) h(candidate)
      P.Wx = {}; P.Wh = {}; P.b = {};
      for (const g of ['z', 'r', 'h']) { P.Wx[g] = mat(H, D, k); P.Wh[g] = mat(H, H, k); P.b[g] = zeros(H); }
    }
    return P;
  }
  build(inDim, H, outDim) {
    this.inDim = inDim; this.H = H; this.outDim = outDim;
    this.P = this.initParams();
    this.resetState();
    return this;
  }
  resetState() {
    this.h = zeros(this.H);
    if (this.kind === 'lstm') this.c = zeros(this.H);
    this.cache = null;
  }
  resetWeights() { this.P = this.initParams(); this.resetState(); }

  /* 单步前向，返回输出向量；同时存缓存 */
  step(x, store) {
    const P = this.P, H = this.H;
    let hNext, gate = null;
    if (this.kind === 'rnn') {
      const a = zeros(H);
      for (let i = 0; i < H; i++) {
        let s = P.bh[i];
        for (let d = 0; d < this.inDim; d++) s += P.Wx[i][d] * x[d];
        for (let j = 0; j < H; j++) s += P.Wh[i][j] * this.h[j];
        a[i] = Math.tanh(s);
      }
      hNext = a;
    } else if (this.kind === 'lstm') {
      const i = zeros(H), f = zeros(H), g = zeros(H), o = zeros(H);
      for (let j = 0; j < H; j++) {
        let si = P.b.i[j], sf = P.b.f[j], sg = P.b.g[j], so = P.b.o[j];
        for (let d = 0; d < this.inDim; d++) { si += P.Wx.i[j][d] * x[d]; sf += P.Wx.f[j][d] * x[d]; sg += P.Wx.g[j][d] * x[d]; so += P.Wx.o[j][d] * x[d]; }
        for (let k = 0; k < H; k++) { si += P.Wh.i[j][k] * this.h[k]; sf += P.Wh.f[j][k] * this.h[k]; sg += P.Wh.g[j][k] * this.h[k]; so += P.Wh.o[j][k] * this.h[k]; }
        i[j] = 1 / (1 + Math.exp(-si)); f[j] = 1 / (1 + Math.exp(-sf)); g[j] = Math.tanh(sg); o[j] = 1 / (1 + Math.exp(-so));
      }
      const cNext = zeros(H), hN = zeros(H);
      for (let j = 0; j < H; j++) { cNext[j] = f[j] * this.c[j] + i[j] * g[j]; hN[j] = o[j] * Math.tanh(cNext[j]); }
      gate = { i, f, g, o, cPrev: this.c.slice(), cNext, hPrev: this.h.slice() };
      this.c = cNext; hNext = hN;
    } else if (this.kind === 'gru') {
      const z = zeros(H), r = zeros(H), hc = zeros(H);
      for (let j = 0; j < H; j++) {
        let sz = P.b.z[j], sr = P.b.r[j];
        for (let d = 0; d < this.inDim; d++) { sz += P.Wx.z[j][d] * x[d]; sr += P.Wx.r[j][d] * x[d]; }
        for (let k = 0; k < H; k++) { sz += P.Wh.z[j][k] * this.h[k]; sr += P.Wh.r[j][k] * this.h[k]; }
        z[j] = 1 / (1 + Math.exp(-sz)); r[j] = 1 / (1 + Math.exp(-sr));
      }
      const hN = zeros(H);
      for (let j = 0; j < H; j++) {
        let s = P.b.h[j];
        for (let d = 0; d < this.inDim; d++) s += P.Wx.h[j][d] * x[d];
        let rh = 0; for (let k = 0; k < H; k++) rh += P.Wh.h[j][k] * (r[k] * this.h[k]);
        s += rh; hc[j] = Math.tanh(s);
        hN[j] = (1 - z[j]) * this.h[j] + z[j] * hc[j];
      }
      gate = { z, r, hc, hPrev: this.h.slice() };
      hNext = hN;
    }
    // 输出（序列模型输出恒为线性分数）
    const y = zeros(this.outDim);
    for (let o = 0; o < this.outDim; o++) {
      let s = P.by[o]; for (let j = 0; j < H; j++) s += P.Wy[o][j] * hNext[j];
      y[o] = s;
    }
    if (store) {
      this.cache = this.cache || { xs: [], hs: [], gates: [], ys: [] };
      this.cache.xs.push(x.slice()); this.cache.hs.push(this.h.slice());
      this.cache.gates.push(gate); this.cache.ys.push(y.slice());
    }
    this.h = hNext;
    return y;
  }

  /* 对一段序列做前向，返回每步输出；reset 时清空状态 */
  forwardSeq(seqX, store) {
    if (store) this.cache = { xs: [], hs: [], gates: [], ys: [] };
    const out = [];
    for (let t = 0; t < seqX.length; t++) out.push(this.step(seqX[t], store));
    if (store) this.cache.hs.push(this.h.slice());   // 最后一步之后的隐状态，供 BPTT/绘制使用
    return out;
  }

  /* BPTT：给定每步目标，返回平均loss。序列模型主要做单步预测(用 h 预测下一步) */
  bptt(targets, lr) {
    const P = this.P, H = this.H, cache = this.cache;
    if (!cache) return 0;
    const T = cache.xs.length;
    // 梯度累加器
    const zero = () => {
      const g = { Wy: mat(this.outDim, H, () => 0), by: zeros(this.outDim) };
      if (this.kind === 'rnn') { g.Wx = mat(H, this.inDim, () => 0); g.Wh = mat(H, H, () => 0); g.bh = zeros(H); }
      else { g.Wx = {}; g.Wh = {}; g.b = {}; const ks = this.kind === 'lstm' ? ['i', 'f', 'g', 'o'] : ['z', 'r', 'h']; for (const k of ks) { g.Wx[k] = mat(H, this.inDim, () => 0); g.Wh[k] = mat(H, H, () => 0); g.b[k] = zeros(H); } }
      return g;
    };
    const G = zero();
    let loss = 0;
    const dh = zeros(H); let dc = this.kind === 'lstm' ? zeros(H) : null;
    for (let t = T - 1; t >= 0; t--) {
      const h = cache.hs[t + 1];  // h after step t
      const hPrev = cache.hs[t];
      const x = cache.xs[t];
      const y = cache.ys[t];
      // 输出梯度
      const dy = zeros(this.outDim);
      for (let o = 0; o < this.outDim; o++) { dy[o] = y[o] - (targets[t][o] || 0); loss += 0.5 * dy[o] * dy[o]; }
      for (let o = 0; o < this.outDim; o++) { G.by[o] += dy[o]; for (let j = 0; j < H; j++) G.Wy[o][j] += dy[o] * h[j]; }
      const dhTotal = zeros(H);
      for (let j = 0; j < H; j++) { let s = dh[j]; for (let o = 0; o < this.outDim; o++) s += dy[o] * P.Wy[o][j]; dhTotal[j] = s; }
      // 通过循环单元反传
      if (this.kind === 'rnn') {
        const dRaw = zeros(H);
        for (let j = 0; j < H; j++) { const th = h[j]; dRaw[j] = dhTotal[j] * (1 - th * th); }
        for (let j = 0; j < H; j++) { G.bh[j] += dRaw[j]; for (let d = 0; d < this.inDim; d++) G.Wx[j][d] += dRaw[j] * x[d]; for (let k = 0; k < H; k++) G.Wh[j][k] += dRaw[j] * hPrev[k]; }
        for (let k = 0; k < H; k++) { let s = 0; for (let j = 0; j < H; j++) s += dRaw[j] * P.Wh[j][k]; dh[k] = s; }
      } else if (this.kind === 'lstm') {
        const g = cache.gates[t];
        const do_ = zeros(H), df = zeros(H), di = zeros(H), dg = zeros(H);
        const tanhc = g.cNext.map(v => Math.tanh(v));
        for (let j = 0; j < H; j++) {
          const dcj = dhTotal[j] * g.o[j] * (1 - tanhc[j] * tanhc[j]) + dc[j];
          do_[j] = dhTotal[j] * tanhc[j] * g.o[j] * (1 - g.o[j]);
          df[j] = dcj * g.cPrev[j] * g.f[j] * (1 - g.f[j]);
          di[j] = dcj * g.g[j] * g.i[j] * (1 - g.i[j]);
          dg[j] = dcj * g.i[j] * (1 - g.g[j] * g.g[j]);
          dc[j] = dcj * g.f[j];
        }
        const gateVals = { i: di, f: df, g: dg, o: do_ };
        for (const key of ['i', 'f', 'g', 'o']) {
          const dv = gateVals[key];
          for (let j = 0; j < H; j++) { G.b[key][j] += dv[j]; for (let d = 0; d < this.inDim; d++) G.Wx[key][j][d] += dv[j] * x[d]; for (let k = 0; k < H; k++) G.Wh[key][j][k] += dv[j] * hPrev[k]; }
        }
        for (let k = 0; k < H; k++) { let s = 0; for (const key of ['i', 'f', 'g', 'o']) for (let j = 0; j < H; j++) s += gateVals[key][j] * P.Wh[key][j][k]; dh[k] = s; }
      } else if (this.kind === 'gru') {
        const g = cache.gates[t];
        const dz = zeros(H), dr = zeros(H), dhc = zeros(H);
        for (let j = 0; j < H; j++) {
          dz[j] = dhTotal[j] * (g.hc[j] - g.hPrev[j]) * g.z[j] * (1 - g.z[j]);
          dhc[j] = dhTotal[j] * g.z[j] * (1 - g.hc[j] * g.hc[j]);
        }
        // r 的梯度需经 Wh.h
        for (let k = 0; k < H; k++) {
          let s = 0; for (let j = 0; j < H; j++) s += dhc[j] * P.Wh.h[j][k] * g.hPrev[k];
          dr[k] = s * g.r[k] * (1 - g.r[k]);
        }
        const gv = { z: dz, r: dr, h: dhc };
        for (const key of ['z', 'r', 'h']) {
          for (let j = 0; j < H; j++) { G.b[key][j] += gv[key][j]; for (let d = 0; d < this.inDim; d++) G.Wx[key][j][d] += gv[key][j] * x[d]; }
        }
        for (let j = 0; j < H; j++) for (let k = 0; k < H; k++) { G.Wh.z[j][k] += dz[j] * g.hPrev[k]; G.Wh.r[j][k] += dr[j] * g.hPrev[k]; G.Wh.h[j][k] += dhc[j] * (g.r[k] * g.hPrev[k]); }
        for (let k = 0; k < H; k++) {
          let s = dhTotal[k] * (1 - g.z[k]);
          for (let j = 0; j < H; j++) { s += dz[j] * P.Wh.z[j][k]; s += dr[j] * P.Wh.r[j][k]; s += dhc[j] * P.Wh.h[j][k] * g.r[k]; }
          dh[k] = s;
        }
      }
    }
    // 更新：返回平均 loss，梯度也按时间步数平均
    const Tn = Math.max(1, T);
    this.applyGrad(G, lr / Tn);
    return loss / Tn;
  }
  applyGrad(G, lr) {
    const P = this.P;
    const sub = (a, b) => { for (let i = 0; i < a.length; i++) { if (Array.isArray(a[i])) sub(a[i], b[i]); else a[i] -= lr * b[i]; } };
    sub(P.Wy, G.Wy); sub(P.by, G.by);
    if (this.kind === 'rnn') { sub(P.Wx, G.Wx); sub(P.Wh, G.Wh); sub(P.bh, G.bh); }
    else { const ks = this.kind === 'lstm' ? ['i', 'f', 'g', 'o'] : ['z', 'r', 'h']; for (const k of ks) { sub(P.Wx[k], G.Wx[k]); sub(P.Wh[k], G.Wh[k]); sub(P.b[k], G.b[k]); } }
  }
}
