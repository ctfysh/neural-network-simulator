# 多维输入输出与多变量信号图 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 新增 MLP「多维回归」(3→2) 与序列「多维序列」(2→2) 两个内置生成任务，并让「信号与预测」小图支持多变量曲线视图（按维度自动切换，1→1 保留现有视图）。

**Architecture:** 数据模型与训练零改动（`Net`/`SeqNet` 已多维就绪）；只改三处——`genData` 新增任务分支、`drawSignal` 按维度分发、新函数 `drawMultiSignal()` + `drawSeqSignal` 的多通道扩展。图表交互全部复用现有 SIG 曲线机制：曲线以变量名为 key 注册进 `SIG.curves`，选中/探针/悬停行为不变。

**Tech Stack:** 零依赖原生 JS（全局脚本，加载顺序 nn.js → editor.js → app.js）；测试用 node `vm` 假 DOM 冒烟 harness（`神经网络模拟器_源码/ui_smoke.js`）；构建产物由 `python3 build.py` 内联生成。

**Spec:** `docs/superpowers/plans/2026-12-27-multivar-signal-design.md`（已随本计划入库；执行者两份都要读）

## Global Constraints

- UI 文案、代码注释、commit message 一律中文。
- 零依赖：不引入任何 npm/package 文件；`nn.js`、`editor.js`、`style.css` 零改动（设计文档明确）。
- 新代码全部写在 `app.js`（全局函数，无模块）；`index.html` 只加 `<option>`。
- 不直接编辑仓库根 `神经网络模拟器.html` 产物：只改源码，在 `神经网络模拟器_源码/` 内运行 `python3 build.py`，`mv 神经网络模拟器.html ../` 后必须 `chmod +x`（build 写 644，仓库追踪 755）。
- 不回归现有行为：1→1 散点视图、单通道序列视图（SIG key 仍为 `pred`/`real`/`raw`）、窗口高亮、pred-info 旧文案与现状完全一致。
- 测试基线：`ui_smoke.js` 现有断言全部保持绿色。harness 仅允许两类基础设施改动：(a) `taskEl.options` 数组增项；(b) `apiCode` 导出表增名。不得删改既有断言。
- harness 运行命令：`node 神经网络模拟器_源码/ui_smoke.js`（Task 1 起以 `__dirname` 定位源码，任意 cwd 可运行）；失败时打印 `FAIL:` 行并以非零码退出，成功时末行 `ALL SMOKE TESTS PASSED`。

## Review Focus

以下是最可能咬人的输入/失效模式，各自由所属任务的测试钉住：

1. **multi 任务切回 1→1 任务**：分发按维度走，若维度残留或曲线未清，视图会卡在多变量形态；必须回到 `pred`/`real` 旧 key。→ Task 2 步骤 1「regression 保持旧视图」断言。
2. **选中多变量曲线（`SIG.sel='p1'`）后切换数据集**：`sigPrune` 必须清掉失效 sel/probe，pred-info 不得引用已消失的变量。→ Task 2 步骤 1「stale SIG.sel 被剪枝」断言。
3. **只有 1 行数据的 CSV**：曲线点数 <2 会被 `sigAdd` 丢弃，`drawMultiSignal` 不得崩溃，pred-info 仍要正常写入。→ Task 2 步骤 1「单行 CSV」断言。
4. **multiseq 数据短于窗口**（样本不足时 `seq.samples` 为空的回退分支）：回退样本必须按通道宽度构造（`[0,0]` 而非 `[0]`），否则多通道绘制取 `r[1]` 得 undefined → NaN。→ Task 3 步骤 1「回退样本通道宽度」断言。
5. **CSV 常数列**（min-max 区间为 0）：归一化分母必须有 `1e-6` 保护，曲线点不得出现 NaN。→ Task 2 步骤 1「常数列无 NaN」断言。

---

### Task 1: 多维回归任务（multi）——数据生成

**Files:**
- Modify: `神经网络模拟器_源码/index.html`（`#data-task` 的 `<option value="binary">二分类</option>` 之后加一行，~84 行）
- Modify: `神经网络模拟器_源码/app.js`（`genData` 的 MLP 分支：在 regression 分支结束与二分类 `} else {`（app.js:531）之间插入 `else if`）
- Create: `神经网络模拟器_源码/ui_smoke.js`（从 `/private/var/folders/hp/k5vrv0tn5rqdtldt9fxprncm0000gn/T/opencode/ui_smoke.js` 复制并打补丁，见步骤 1）
- Note: `docs/superpowers/plans/2026-12-27-multivar-signal.md`（本计划）与 `...-design.md`（设计文档）已就位，随 Task 1 一并提交即可
- Test: `神经网络模拟器_源码/ui_smoke.js`（新测试块插在文件末尾 LSTM 字号测试之后、`console.log(process.exitCode ...)` 汇总行之前）

**Interfaces:**
- Consumes: 现有 `genData`/`syncDataControls`/`buildNetwork`（app.js:481-546）；随机助手 `randn()`。
- Produces: 任务值 `'multi'`；`genData('multi')` → `data.inDim=3`、`data.outDim=2`，`xs` 行长 3、`ys` 行长 2。Task 2 的图表分发依赖此任务与数据形状。

- [ ] **Step 1: harness 入库 + 补丁 + 写失败测试**

复制 harness 并打两个补丁：

```bash
cp /private/var/folders/hp/k5vrv0tn5rqdtldt9fxprncm0000gn/T/opencode/ui_smoke.js 神经网络模拟器_源码/ui_smoke.js
```

补丁 a（第 2-3 行，路径改为随文件位置解析）：

```js
// 旧：
const path = '/Users/tiger/Downloads/神经网络模拟器/神经网络模拟器_源码/';
const srcs = ['nn.js', 'editor.js', 'app.js'].map(f => fs.readFileSync(path + f, 'utf8')).join('\n;\n');
// 新：
const srcDir = __dirname + '/';
const srcs = ['nn.js', 'editor.js', 'app.js'].map(f => fs.readFileSync(srcDir + f, 'utf8')).join('\n;\n');
```

补丁 b（第 59 行，任务选项加 `multi`）：

```js
taskEl.options = ['regression', 'binary', 'multi', 'next', 'sine'].map(v => ({ value: v, disabled: false }));
```

在末尾汇总行之前插入测试块（harness 默认 `data-n=100`、`data-noise=0.05`、`data-fn=sine`；`oneEpoch(lr)` 同步返回平均损失）：

```js
// —— 多维回归任务（multi）——
taskEl.value = 'multi';
api.setNetType('mlp');
api.genData();
assert(api.data.inDim === 3 && api.data.outDim === 2, 'multi data is 3→2');
assert(api.data.xs.length === 100 && api.data.xs.every(r => r.length === 3) && api.data.ys.every(r => r.length === 2), 'multi row widths correct');
assert(api.data.xs.every(r => r.every(v => v >= -2.0001 && v <= 2.0001)), 'multi inputs within U(-2,2)');
assert(api.net.inputs().length === 3 && api.net.outputs().length === 2, 'multi rebuilds network to 3→2');
assert(getEl('row-fn').style.display === 'none' && getEl('row-noise').style.display === 'flex', 'multi hides fn row, keeps noise row');
assert(api.data.ys.every((r, i) => Math.abs(r[0] - (Math.sin(api.data.xs[i][0][0]) + 0.5 * api.data.xs[i][1][0])) < 0.5), 'multi y1 tracks sin(x1)+0.5x2');
assert(Number.isFinite(api.oneEpoch(0.05)), 'multi oneEpoch finite');
```

- [ ] **Step 2: 运行 harness，确认新断言 RED**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 打印 `FAIL: multi data is 3→2`、`FAIL: multi row widths correct`、`FAIL: multi rebuilds network to 3→2`、`FAIL: multi y1 tracks…`（当前 `multi` 落进二分类 else 分支 → 2→1），末行 `SOME TESTS FAILED`，退出码非零。既有断言仍全绿。

- [ ] **Step 3: 实现**

`index.html`：`<option value="binary">二分类</option>` 之后加：

```html
          <option value="multi">多维回归 (3→2)</option>
```

`app.js` `genData`：在 `if (task === 'regression') {...}` 与末尾二分类 `} else {` 之间插入（公式为设计文档钉死值，逐字实现；噪声滑块对两个输出生效）：

```js
  } else if (task === 'multi') {
    // 多维回归：y1 非线性（依赖 x1/x2），y2 线性（依赖 x1/x3）；x1 被两输出共享
    data.inDim = 3; data.outDim = 2;
    for (let i = 0; i < n; i++) {
      const x1 = -2 + 4 * Math.random(), x2 = -2 + 4 * Math.random(), x3 = -2 + 4 * Math.random();
      data.xs.push([x1, x2, x3]);
      data.ys.push([Math.sin(x1) + 0.5 * x2 + randn() * noise,
                    0.4 * x1 + 0.6 * x3 + randn() * noise]);
    }
```

`syncDataControls` 无需改动：`multi` 不在 `seqOnly` 中 → 序列模式下自动禁用、MLP 下可用；`row-fn` 对非 regression/sine 自动隐藏；`row-noise` 仅 binary 隐藏。`genData` 末尾的维度不匹配重建逻辑自动复用。

- [ ] **Step 4: 运行 harness，确认全绿**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 新断言全部 `ok:`，末行 `ALL SMOKE TESTS PASSED`，退出码 0。

- [ ] **Step 5: 提交**

```bash
git add docs/ 神经网络模拟器_源码/ui_smoke.js 神经网络模拟器_源码/index.html 神经网络模拟器_源码/app.js
git commit -m "feat: 新增多维回归任务（3 输入 → 2 输出）"
```

---

### Task 2: 多变量信号图 drawMultiSignal + 视图按维度切换

**Files:**
- Modify: `神经网络模拟器_源码/app.js`
  - `sigNearestX`（~759-765 行）泛化
  - `drawSignal` 分发（~780 行，`if (!data.xs.length) return;` 之后加一行）
  - 新函数 `drawMultiSignal()`（插在 `drawSignal` 结束、`/* 序列模式的信号图…*/` 注释 ~836 行之前）
- Test: `神经网络模拟器_源码/ui_smoke.js`（`apiCode` 导出表加 `sigNearestX`；末尾追加测试块）

**Interfaces:**
- Consumes: Task 1 的 `'multi'` 任务与 3→2 数据；现有 `SIG`/`sigAdd(key, pts, meta)`/`sigStroke`/`sigPrune`/`drawSigProbe`/`minMax`/`_drawAll`（`sigAdd` 要求 pts ≥2 才注册）。
- Produces（Task 3 的序列多通道沿用同一套约定）：
  - `drawMultiSignal()`：无参；读 `data`/`net`；结尾依次 `sigPrune(); drawSigProbe(); _drawAll();`；`!SIG.probe` 时写 `pred-info`（与 1→1 版一致，探针存在时不覆盖）。
  - 曲线 key 与 meta：输入 `x1..x{inDim}` meta `{kind:'in', name}`；标签 `y1..y{outDim}` meta `{kind:'label', name}`；预测 `p1..p{outDim}` meta `{kind:'pred', name}`。pts 元素 `{x, y, i, vx, vy}`：`i` = 样本编号 0..N-1，`vx` = 样本编号，`vy` = 该变量原始值，`x`/`y` = 像素坐标。
  - 色族（注册时同步写 `SIG_COLORS[key]`，使 `sigStroke` 的选中/悬停样式生效）：
    `FAM = { in: ['#3b82f6','#60a5fa','#93c5fd'], label: ['#22c55e','#4ade80','#86efac'], pred: ['#f59e0b','#fbbf24','#fde68a'] }`，族内按变量序号 `j % 3` 取色。
  - 归一化：每变量独立 min-max，分母 `Math.max(1e-6, 区间)`，上下各留 10% 边距（区间为 0 时兜底 `|| 0.5`，与现有 `pad2` 写法一致）；**预测变量的取值范围 = 标签 ∪ 全部预测**，防止预测越界出画。
  - `sigNearestX(px)` 新语义：优先当前 `SIG.sel` 曲线 → 否则第一条 `meta.kind === 'pred'` 曲线 → 再退回旧 key `'pred'`/`'raw'`（兼容 1→1 与单通道序列视图）。

- [ ] **Step 1: 写失败测试**

harness `apiCode` 导出表（~86 行）`sigPrune,` 之后加 `sigNearestX,`。在末尾追加测试块：

```js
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
```

- [ ] **Step 2: 运行 harness，确认新断言 RED**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: `FAIL: multi view draws >=7 curves…`（当前多维数据走 1→1 路径且 inDim≠1 时不注册任何曲线）、`FAIL: sigNearestX defaults…`（返回 null）、CSV 相关 FAIL 等；既有断言仍全绿。

- [ ] **Step 3: 实现**

a) `drawSignal` 分发——在 `if (!data.xs.length) return;` 之后加一行：

```js
  if ((data.inDim || 1) > 1 || (data.outDim || 1) > 1) { drawMultiSignal(); return; }
```

b) `sigNearestX` 首行选择逻辑替换为（其余不变）：

```js
function sigNearestX(px) {
  const c = (SIG.sel && SIG.curves.find(c => c.key === SIG.sel))
    || SIG.curves.find(c => c.meta && c.meta.kind === 'pred')
    || SIG.curves.find(c => c.key === 'pred' || c.key === 'raw');
  if (!c) return null;
  // …（原有最近点逻辑不动）
```

c) 新函数 `drawMultiSignal()`，结构（模板参照 `drawSeqSignal` 的头尾；线宽：输入 1.2、标签 1.8、预测 2.2；圆点半径 2）：

1. `const N = data.xs.length; if (!N) return;`；`const preds = data.xs.map(r => net.forward(r));`（逐样本前向）。注意：循环结束后网络停留在**最后一个样本**的激活上，而 pred-info 展示中间样本——为对齐 1→1 版语义（app.js:801-808 的保存/恢复），在结尾 `_drawAll()` 之前补一次 `net.forward(data.xs[m])`（`m` 为中间样本下标），使主画布激活与 pred-info 一致。
2. 变量值数组：输入第 j 列 = `data.xs.map(r => r[j])`；标签第 j 列 = `data.ys.map(r => r[j])`；预测第 j 列 = `preds.map(r => r[j])`。
3. 每变量 min-max（预测变量范围 = 标签列 ∪ 预测列）+ 10% 边距 + `1e-6`/`|| 0.5` 双重保护（Review Focus #5）。
4. x 映射按样本编号：`xOf = i => pad + i / Math.max(1, N - 1) * (W - 2 * pad)`。
5. 逐变量画曲线：按序连线 + 小圆点；注册 `sigAdd(key, pts, { kind, name })` 前先把族色写入 `SIG_COLORS[key]`，再 `sigStroke(key, 线宽)`（选中高亮自动生效）。
6. 图内顶部紧凑横排图例（canvas 内绘制，9.5px）：每条曲线一个 6×6 色块 + key 名（`x1`/`y1`/`p1`…），自 `pad` 起排，超出 `W - 10` 即停。
7. `pred-info`（仅 `!SIG.probe` 时）：中间样本 `m = Math.floor(N / 2)`，文案格式钉死为
   `输入 [x1=…, x2=…, x3=…] ｜ 真实 [y1=…, y2=…] ｜ 模拟 [p1=…, p2=…]`
   （输入/真实 `toFixed(2)`，模拟 `toFixed(3)`），尾部沿用 1→1 版的 `<span class="sig-tip">点击图框内曲线可选中</span>` 与 `已选：…` 后缀（app.js:826-828 同款）。
8. 结尾：`sigPrune(); drawSigProbe(); _drawAll();`

- [ ] **Step 4: 运行 harness，确认全绿**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 新断言全部 `ok:`（含 Review Focus #1/#2/#3/#5 四条），末行 `ALL SMOKE TESTS PASSED`。

- [ ] **Step 5: 提交**

```bash
git add 神经网络模拟器_源码/app.js 神经网络模拟器_源码/ui_smoke.js
git commit -m "feat: 信号与预测多变量视图（按维度自动切换，1→1 保持原样）"
```

---

### Task 3: 多维序列任务（multiseq）+ 序列图多通道

**Files:**
- Modify: `神经网络模拟器_源码/index.html`（`<option value="sine">` 之后加一行，~86 行）
- Modify: `神经网络模拟器_源码/app.js`
  - `syncDataControls`：`seqOnly` 数组（~483 行）
  - `genData` 序列分支：维度赋值 + multiseq 生成（~501-522 行）
  - `makeSeqSamples`：多通道泛化（~613-645 行）
  - `drawSeqSignal`：多通道分发 + 新助手 `drawSeqMulti(sm)`（~837-886 行）
- Test: `神经网络模拟器_源码/ui_smoke.js`（`taskEl.options` 加 `'multiseq'`；末尾追加测试块）

**Interfaces:**
- Consumes: Task 2 的 meta.kind 约定（`'raw'`/`'pred'`）与泛化后的 `sigNearestX`；`drawSeqSignal` 现有窗口高亮、`tgtIdx`、`drawSigProbe`、`seq.forwardSeq(x, true)`。
- Produces:
  - `genData('multiseq')` → `data.inDim=2`、`data.outDim=2`；`xs` 行 `[c1, c2]`、`ys` 行 `[y1, y2]`；沿用 sine 的 nSeq 段切分与 `makeSeqSamples` 的 per 滑窗。
  - `makeSeqSamples`：multiseq 时 `seq.series = data.xs`（二维行）、`seq.targetSeries = data.ys`；样本 `x = data.xs.slice(s, s+T)`、`y = data.ys.slice(s, s+T)`（同一 t 对齐，start=s）。`'next'`/`'sine'` 保持原一维扁平化，逐字节不变。空回退样本的行宽改为 `data.inDim`/`data.outDim`（单通道任务仍得 `[0]`，行为不变）。
  - `drawSeqMulti(sm)`：由 `drawSeqSignal` 在 `sm` 守卫之后分发：`if ((data.inDim || 1) > 1 || (data.outDim || 1) > 1) { drawSeqMulti(sm); return; }`。raw 曲线 key `raw1..raw{inDim}`（绿系细线，meta `{kind:'raw'}`，画整条 `seq.series` 列）；预测曲线 key `pred1..pred{outDim}`（琥珀，meta `{kind:'pred'}`，窗口内 `tgtIdx` 对齐）；标签为各输出通道散点（不 sigAdd）。每通道独立归一化（raw 通道按 series 列；输出通道按 标签列 ∪ 预测列；`1e-6` + `|| 0.5` 保护）。窗口高亮公式与现状相同。pred-info 文案钉死：`窗口#{si+1}/{samples.length} · y1 预测=…/目标=… · y2 …`（`toFixed(3)`）+ 原 hint 与已选后缀。单通道（1→1）序列走原路径，key 仍 `raw`/`pred`，文案不变。

- [ ] **Step 1: 写失败测试**

harness 一处基础设施改动：`taskEl.options` 数组加 `'multiseq'`（放在 `'sine'` 后）。末尾追加测试块：

```js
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
assert(sk.includes('raw1') && sk.includes('raw2') && sk.includes('pred1') && sk.includes('pred2'), 'seq multi view keys raw1-2/pred1-2');
assert(!sk.includes('raw') && !sk.includes('pred'), 'seq multi view does not reuse old keys');
const sinfo = getEl('pred-info').innerHTML;
assert(sinfo.includes('预测') && sinfo.includes('目标') && sinfo.includes('y1'), 'seq multi pred-info per channel');
// 单通道序列保持原样
taskEl.value = 'sine'; api.genData(); api.drawSignal();
const sk2 = api.SIG.curves.map(c => c.key);
assert(sk2.includes('raw') && sk2.includes('pred') && !sk2.includes('raw1'), 'sine keeps single-channel keys');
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
```

- [ ] **Step 2: 运行 harness，确认新断言 RED**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: `FAIL: multiseq data is 2→2`（当前 `syncDataControls` 把 multiseq 强制回 `sine` → 1→1）、其余 multiseq 断言连带 FAIL；既有断言仍全绿。

- [ ] **Step 3: 实现**

a) `index.html`：`<option value="sine">序列拟合 (逐点)</option>` 之后加：

```html
          <option value="multiseq">多维序列 (2→2)</option>
```

b) `syncDataControls`：`const seqOnly = ['next', 'sine'];` → `const seqOnly = ['next', 'sine', 'multiseq'];`

c) `genData` 序列分支：开头 `data.inDim = 1; data.outDim = 1;` 改为：

```js
    if (task === 'multiseq') { data.inDim = 2; data.outDim = 2; } else { data.inDim = 1; data.outDim = 1; }
```

生成逻辑在 `if (task === 'next') {...}` 与 sine `} else {` 之间插入（公式为设计文档钉死值；设计文档未对 multiseq 提噪声，但噪声滑块对该任务可见，故对两个输出通道一致施加，与 sine 任务保持同一语义）：

```js
    } else if (task === 'multiseq') {
      // 多维序列：输入 c1=sin(0.3t+φ)、c2=cos(0.13t+φ₂)；输出 y1=c1 的下一步（时序依赖）、y2=瞬时混合
      for (let s = 0; s < data.nSeq; s++) {
        const ph = Math.random() * 6.28, ph2 = Math.random() * 6.28;
        const len = Math.max(12, Math.floor(Math.max(40, n) / data.nSeq));
        for (let i = 0; i < len; i++) {
          const c1 = Math.sin(0.3 * i + ph), c2 = Math.cos(0.13 * i + ph2);
          data.xs.push([c1, c2]);
          data.ys.push([Math.sin(0.3 * (i + 1) + ph) + randn() * noise,
                        0.5 * c1 + 0.5 * c2 + randn() * noise]);
        }
      }
```

d) `makeSeqSamples`：
- `seq.series = flat; seq.targetSeries = tgt;` 改为：

```js
  const multi = data.inDim > 1 || data.outDim > 1;
  seq.series = multi ? data.xs : flat;
  seq.targetSeries = multi ? data.ys : tgt;
```

- 样本构造在 `if (ts === 'next')` 之前加 multiseq 分支（沿用 sine 的 per 切分；与 sine 分支同构，只是保留整行）：

```js
  if (ts === 'multiseq') {
    const per = data.nSeq ? Math.max(4, Math.floor(data.xs.length / Math.max(1, data.nSeq))) : 1;
    for (let s = 0; s + T <= data.xs.length; s += per) {
      seq.samples.push({ x: data.xs.slice(s, s + T), y: data.ys.slice(s, s + T), start: s });
    }
  } else if (ts === 'next') {
```

- 空回退行改为按通道宽度（单通道任务结果仍为 `[[0],…]`，行为不变）：

```js
  if (!seq.samples.length) seq.samples.push({
    x: Array.from({ length: T }, () => Array(Math.max(1, data.inDim)).fill(0)),
    y: Array.from({ length: T }, () => Array(Math.max(1, data.outDim)).fill(0)),
    start: 0
  });
```

e) `drawSeqSignal`：`if (!sm) {...}` 守卫之后加一行分发：

```js
  if ((data.inDim || 1) > 1 || (data.outDim || 1) > 1) { drawSeqMulti(sm); return; }
```

新助手 `drawSeqMulti(sm)`（画布已由 `drawSeqSignal` 清屏；结构模板 = 现 `drawSeqSignal` 单通道版，逐通道归一化）：
1. `const T = sm.x.length; const series = seq.series || [];`（multiseq 下为二维行）；`seq.resetState(); const pred = seq.forwardSeq(sm.x, true);`
2. 时间轴 `sxIdx` 与窗口高亮：与现状同公式（`N = Math.max(1, series.length - 1)`，`start = sm.start || 0`，`tgtIdx = i => start + i`——multiseq 逐点对齐，天然落入非 `'next'` 分支语义）。
3. raw 通道 k（0..inDim-1）：色 `['#22c55e','#4ade80','#86efac'][k % 3]` 写入 `SIG_COLORS['raw'+(k+1)]`；范围 = series 第 k 列 min-max（保护同 Task 2）；细线（1px）画整条序列；`sigAdd('raw'+(k+1), pts, { kind: 'raw' })`；选中/悬停用 `sigStroke`，否则淡绿（同现状 raw 的 `rgba(34,197,94,.3)` 处理）。
4. 输出通道 m（0..outDim-1）：范围 = `sm.y` 第 m 列 ∪ `pred` 第 m 列 min-max（保护同上）；预测琥珀线（2px，key `pred'+(m+1)`，meta `{kind:'pred'}`，点 `{x: sxIdx(tgtIdx(i)), y, i: tgtIdx(i), vx: tgtIdx(i), vy: pred[i][m]}`，`sigStroke`）；标签散点绿 2px（不 sigAdd）。
5. `pred-info`（仅 `!SIG.probe`）：`窗口#${(seq.si || 0) + 1}/${seq.samples.length} · ` 后接每个输出通道 `y${m+1} 预测=${pred[last][m].toFixed(3)}/目标=${sm.y[last][m].toFixed(3)}`（` · ` 分隔），尾部沿用现状的 `<span class="sig-tip">…</span>` 与 `已选：…` 后缀。
6. 结尾：`sigPrune(); drawSigProbe(); _drawAll();`

注：CSV 导入序列只可能是 2 列（`parseCSV` 强制 `width === 2` → 1→1），不会进入多通道路径；`makeSeqSamples` 的 multiseq 分支即使遇到 1→1 数据，行切片结果与原一维路径同形，无兼容问题。

- [ ] **Step 4: 运行 harness，确认全绿**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 新断言全部 `ok:`（含 Review Focus #4），既有断言（含序列/字体/编辑卡全部旧测试）全绿，末行 `ALL SMOKE TESTS PASSED`。

- [ ] **Step 5: 提交**

```bash
git add 神经网络模拟器_源码/app.js 神经网络模拟器_源码/index.html 神经网络模拟器_源码/ui_smoke.js
git commit -m "feat: 新增多维序列任务（2 通道 → 2 通道）与序列信号图多通道视图"
```

---

### Task 4: 全量回归与构建产物

**Files:**
- Modify: `神经网络模拟器.html`（仓库根，构建产物——只能由 build.py 生成，不得手编）

**Interfaces:**
- Consumes: Task 1-3 的全部源码改动。
- Produces: 与源码同步的已提交单文件产物。

- [ ] **Step 1: 全量 harness 回归**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 无任何 `FAIL:` 行；末行 `ALL SMOKE TESTS PASSED`；退出码 0。若红，回到对应任务修复后重跑，禁止在此任务修改断言凑绿。

- [ ] **Step 2: 构建产物**

```bash
cd 神经网络模拟器_源码 && python3 build.py && mv 神经网络模拟器.html ../ && chmod +x ../神经网络模拟器.html
```

Expected: build.py 无报错（其内部已对每个 `<script>` 块跑 `node --check`）。

- [ ] **Step 3: 验证产物**

```bash
grep -c 'multiseq' 神经网络模拟器.html        # ≥ 2（option + 代码）
grep -c 'drawMultiSignal' 神经网络模拟器.html  # ≥ 2（定义 + 调用）
grep -c '多维回归' 神经网络模拟器.html         # ≥ 1
ls -l 神经网络模拟器.html                      # 权限 -rwxr-xr-x（755）
```

- [ ] **Step 4: 提交**

```bash
git add -A && git commit -m "build: 重建单文件产物（多维输入输出与多变量信号图）"
```

最后 `git log --oneline | head -6` 核对：本次特性共 4 个新提交（Task 1-4），工作区干净。