# 自定义输入/输出个数与信号图图例开关 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 让「多维回归」「多维序列」支持任意 N→M（1..8）维度并让 CSV 导入复用「输出个数」框；同时给两张多变量信号图加入「分类 + 逐变量」可点击图例开关，并统一两张图的键名为 `x1..xN` / `y1..yM` / `p1..pM`。

**Architecture:** 只改 `app.js` 与 `index.html`：`syncDataControls` 管理维度框显隐、按任务记忆（`DIM_STORE`）与离开存档；`genData` / `makeSeqSamples` / `parseCSV` 改为维度驱动；`setNetType` 修复 seq→seq 误重置多任务。信号图扩展 `SIG`（`chips`/`chipHover`/`hidden`/`groups`），新增共享 `drawSigLegend` 与 chip 点击/悬停处理，`drawMultiSignal` / `drawSeqMulti` 接入隐藏过滤；序列多通道键名改为 `x*/p*`，输入改为蓝系。`nn.js` / `editor.js` / `style.css` 零改动。

**Tech Stack:** 零依赖原生 JS（全局脚本，加载顺序 nn.js → editor.js → app.js）；node `vm` 假 DOM 冒烟 harness（`神经网络模拟器_源码/ui_smoke.js`）；构建产物由 `python3 build.py` 内联生成。

**Spec:** `docs/superpowers/plans/2026-12-28-custom-dims-design.md`（已入库；执行者两份都要读）

## Global Constraints

- UI 文案、代码注释、commit message 一律中文。
- 零依赖：不引入 npm/package 文件；`nn.js`、`editor.js`、`style.css` 零改动。
- 不直接编辑仓库根 `神经网络模拟器.html`：只改源码，在 `神经网络模拟器_源码/` 内运行 `python3 build.py`，`mv 神经网络模拟器.html ../` 后必须 `chmod +x`（build 写 644，仓库追踪 755）。
- 不回归固定任务：`regression` 1→1、`binary` 2→1、`next`/`sine` 1→1；1→1 散点图键 `real`/`pred`、单通道序列键 `raw`/`pred` 不变。维度范围 1..8；默认 `multi` 3→2、`multiseq` 2→2。
- `SIG.hidden` 是会话级内存状态（刷新重置，不写 localStorage），跨重绘/生成/切任务保持。
- 测试基线：`ui_smoke.js` 现有 122 条断言保持绿。允许的既有改动只有：(a) multiseq 键名断言（原 L451/452）与 sine 单通道守卫（原 L458）随统一命名更新为 `x1/x2/p1/p2` 与 `!x1/!p1`，共 3 行（Task 4）；(b) 既有「多维 CSV 导入（3 输入 → 1 输出）」导入前置 `data-outdim='1'`（Task 2，仅前置设置不改断言）。新增断言只追加在现有测试块之后、`console.log(process.exitCode ...)` 之前。
- harness 运行：`node 神经网络模拟器_源码/ui_smoke.js`；成功末行 `ALL SMOKE TESTS PASSED`、退出码 0；失败打印 `FAIL:` 行并退出码非零。
- TDD：每个任务先写失败测试并确认 RED，再实现，再跑绿，最后提交。

## Review Focus

以下是最可能咬人的输入/失效模式，各自由所属任务测试钉住：

1. **分类开关混合态与选中剪枝**：某分类已部分隐藏时点分类 chip 必须恢复整类而非隐藏整类；整类隐藏时若 `SIG.sel`/`SIG.probe` 指向隐藏曲线，必须被 `sigPrune` 清空。→ Task 3 测试 18。
2. **隐藏状态跨重绘与折行**：隐藏单变量/整类后重新生成数据仍保持隐藏且不崩溃；多变量（3→4 共 11 个变量 chip）图例折行后所有 chip 仍落在画布内、点击命中正确。→ Task 3 测试 19、Task 4 测试 20 与 3→4 折行断言。
3. **CSV 输出列数与校验/回填**：`multi`/`multiseq` 下 CSV 用输出框列数切分；`width <= M` 或 `inDim > 8` 必须拒绝且数据不变；`next` 多列 CSV 必须拒绝（2 列仍可用）；导入成功后维度框与 `DIM_STORE` 回填，随后生成按导入维度。→ Task 2 测试 8–11。
4. **维度记忆与模式切换**：改了框但未点生成就切网络类型仍要记住；RNN→LSTM 等 seq→seq 切换不得把 `multiseq` 改回 `sine`；`multi` 与 `multiseq` 各自记住维度。→ Task 1 测试 5、12、13。
5. **1→1 视图不受影响**：`multiseq` 1→1 走单通道 `raw`/`pred`；`regression` 与单通道 `sine` 无图例 chip；固定任务隐藏维度框且维度/视图 key 不变。→ Task 1 测试 7、Task 3 测试 21、既有断言。

---

### Task 1: 维度可配置（面板 + 生成 + 样本切窗 + setNetType 修复）

**Files:**
- Modify: `神经网络模拟器_源码/index.html`（数据面板 `#data-task` 约 L81-110）
- Modify: `神经网络模拟器_源码/app.js`（`syncDataControls`/`genData` 约 L481-567、`makeSeqSamples` 约 L634-677、`setNetType` 约 L1156-1192）
- Modify: `神经网络模拟器_源码/ui_smoke.js`（基础设施约 L54 后补维度框初值；末尾追加测试）
- Note: 本计划 `docs/superpowers/plans/2026-12-28-custom-dims.md` 随 Task 1 提交

**Interfaces:**
- Consumes: 现有 `syncDataControls`、`genData`、`makeSeqSamples`、`setNetType`、`buildNetwork`、`randn()`。
- Produces（后续任务依赖）：
  - DOM：`#row-indim`、`#row-outdim`（`.row`，`style.display` 在 `flex`/`none` 间切换）、`#data-indim`（初始 `value="3"`）、`#data-outdim`（初始 `value="2"`）。
  - `const SEQ_TASKS = ['next', 'sine', 'multiseq'];`
  - `const DIM_TASKS = ['multi', 'multiseq'];`
  - `const DIM_STORE = { multi: [3, 2], multiseq: [2, 2] };`
  - `dimClamp(v, dflt) -> number`：`Math.round(+v)`，非有限数回退 `dflt`，夹到 `[1, 8]`。
  - `readTaskDims(task) -> [inDim, outDim]`：读两框 → `dimClamp`（默认取 `DIM_STORE[task]`）→ 写回输入框（String）→ 更新 `DIM_STORE[task]` → 返回数组。
  - `let dimShownTask = null;`（当前显示维度的任务名或 null，供 `syncDataControls` 离开存档/进入填框）。
  - `genData`：`multi` 可配置 N→M（公式见下）；`multiseq` 可配置 N→M（公式见下）；其他任务保持原维度。

- [ ] **Step 1: 写失败测试（harness 初值 + 追加 Task 1 断言）**

在 `ui_smoke.js` 基础设施 inputs 区（`data-noise` 赋值附近）加：

```js
Object.assign(getEl('data-indim'), { value: '3' });
Object.assign(getEl('data-outdim'), { value: '2' });
```

在 `(async () => { ... })()` 内、现有测试块之后、`console.log(process.exitCode ? ...)` 之前追加：

```js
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
```

- [ ] **Step 2: 运行 harness 确认 RED**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 新增断言多为 `FAIL:`（`multi shows dim rows`、`multi 4→3 row widths`、`seq→seq switch keeps multiseq task and dims`、`dims remembered when leaving…` 等），既有断言仍全绿（当前 `data-indim` 未实现、`setNetType` 会把 multiseq 改回 sine、genData 固定 3→2/2→2），末行 `SOME TESTS FAILED`，退出码非零。

- [ ] **Step 3: 实现 Task 1**

`index.html` 数据面板：
- `<option value="multi">多维回归 (3→2)</option>` 改为 `多维回归 (N→M)`；`<option value="multiseq">多维序列 (2→2)</option>` 改为 `多维序列 (N→M)`。
- `#data-task` 行之后插入：

```html
      <div class="row" id="row-indim">
        <label>输入个数</label>
        <input id="data-indim" type="number" value="3" min="1" max="8">
      </div>
      <div class="row" id="row-outdim">
        <label>输出个数</label>
        <input id="data-outdim" type="number" value="2" min="1" max="8">
      </div>
```

- 底部 `.hint` 改为：`CSV 格式：每行 <code>x,y</code>（回归）或 <code>x1,x2,...,label</code>。多维回归/多维序列下「输出个数」即 CSV 输出列数（取最后 M 列），其余列为输入；其他任务 CSV 输出固定 1 列。`（保持一个 `<p class="hint">`）。

`app.js`：
- 在 `let data = ...` 附近定义 `SEQ_TASKS`、`DIM_TASKS`、`DIM_STORE`、`let dimShownTask = null;`；实现 `dimClamp(v, dflt)` 与 `readTaskDims(task)`（读 `data-indim`/`data-outdim`；默认取 `DIM_STORE[task]`；`inDim`/`outDim` 分别夹紧后写回两个框的 String 值并写 `DIM_STORE[task] = [inDim, outDim]`，返回 `[inDim, outDim]`）。`dimClamp` 的 `+v` 空串按 0 处理夹到 1，非有限数回退 `dflt`，四舍五入后夹到 `[1,8]`。
- `syncDataControls()`：`seqOnly` 改用 `SEQ_TASKS`。读取 `v = task.value` 后：
  1. 若 `dimShownTask && dimShownTask !== v`，`DIM_STORE[dimShownTask] = readTaskDims(dimShownTask)`（离开存档，覆盖 onchange 与 setNetType 两条离开路径及「改了框没生成」的情况）。
  2. 若 `DIM_TASKS.includes(v)` 且 `v !== dimShownTask`，把 `DIM_STORE[v]` 的两个值填入 `data-indim`/`data-outdim`。
  3. `dimShownTask = DIM_TASKS.includes(v) ? v : null`。
  4. `row-indim` 与 `row-outdim` 的 `style.display = DIM_TASKS.includes(v) ? 'flex' : 'none'`。
  5. 其余现有逻辑（禁用 option、自动回退任务、row-fn/row-noise 显隐、`data.task = v`）保留。
- `genData()`：
  - `isSeq()` 分支：`if (task === 'multiseq') { [data.inDim, data.outDim] = readTaskDims('multiseq'); } else { data.inDim = 1; data.outDim = 1; }`；`task === 'multiseq'` 分支改为通用生成：
    - 预计算 `freqs = Array.from({ length: data.inDim }, (_, k) => k === 0 ? 0.3 : 0.13 / k)`；
    - 每段随机相位 `phs = Array.from({ length: data.inDim }, () => Math.random() * 6.28)`；段切分/`len` 与原代码一致；
    - 每时刻 `cs = freqs.map((f, k) => Math.sin(f * i + phs[k]))`，`data.xs.push(cs)`；
    - 每个输出 `m = 0..outDim-1`：`a = Math.floor(m / 2) % inDim`；偶数 `m`：`Math.sin(freqs[a] * (i + 1) + phs[a]) + randn() * noise`；奇数 `m`：`b = inDim > 1 ? (a + 1) % inDim : a`，`0.5 * cs[a] + 0.5 * cs[b] + randn() * noise`；组成 `ys` 后 `data.ys.push(ys)`。
  - MLP 分支 `task === 'multi'`：先 `[data.inDim, data.outDim] = readTaskDims('multi')`；每样本生成 `xs = Array.from({ length: data.inDim }, () => -2 + 4 * Math.random())` 并 push；每个输出 `j = 0..outDim-1`：`a = Math.floor(j / 2) % data.inDim`；偶数 `j`：`b = data.inDim > 1 ? (a + 1) % data.inDim : a`，`Math.sin(xs[a]) + 0.5 * xs[b] + randn() * noise`；奇数 `j`：`let b = (a + 2) % data.inDim; if (b === a && data.inDim > 1) b = (a + 1) % data.inDim;`，`0.4 * xs[a] + 0.6 * xs[b] + randn() * noise`；组成 `ys` 后 `data.ys.push(ys)`。默认 3→2 与旧公式逐字一致。
- `makeSeqSamples()`：把首个分支条件 `if (ts === 'multiseq')` 改为 `if (multi)`（分支体原样保留）；`else if (ts === 'next')` 与 `else` 保持逐字不变；`seq.series`/`seq.targetSeries` 条件式不变。
- `setNetType()`：删除无条件重置任务的 `if (s) {...} else if (...) {...}`，替换为仅 `s !== wasSeq` 时切换：

```js
  if (s !== wasSeq) {
    if (s) {
      if (!SEQ_TASKS.includes(task.value)) { task.dataset.prev = task.value; task.value = 'sine'; }
    } else if (SEQ_TASKS.includes(task.value)) {
      task.value = task.dataset.prev || 'regression';
    }
  }
```

- [ ] **Step 4: 运行 harness 确认 GREEN**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: Task 1 新增断言全部 `ok:`，既有断言全部保持 `ok:`，末行 `ALL SMOKE TESTS PASSED`，退出码 0。

- [ ] **Step 5: 提交**

```bash
git add docs/superpowers/plans/2026-12-28-custom-dims.md 神经网络模拟器_源码/index.html 神经网络模拟器_源码/app.js 神经网络模拟器_源码/ui_smoke.js
git commit -m "feat: 多维回归/多维序列支持自定义输入输出个数"
```

---

### Task 2: CSV 导入输出列数可配置 + 校验 + 维度回填

**Files:**
- Modify: `神经网络模拟器_源码/app.js`（`parseCSV` 约 L568-606）
- Test: `神经网络模拟器_源码/ui_smoke.js`（既有 ~L415 CSV 导入前插前置设置；末尾追加 Task 2 断言）

**Interfaces:**
- Consumes: Task 1 的 `SEQ_TASKS`/`DIM_TASKS`/`DIM_STORE`/`dimClamp`/`readTaskDims`/维度驱动的 `makeSeqSamples`；`toast(msg)`。
- Produces: `parseCSV(text)`：
  - 当前任务值属于 `DIM_TASKS` 时 `M = dimClamp(document.getElementById('data-outdim').value, 1)` 并把 `M` 写回 `data-outdim.value`；否则 `M = 1`。
  - 新增校验（在既有空/表头/非数字/列数一致/width<2 校验之后）：`width <= M` 拒绝；`inDim = width - M > 8` 拒绝；`isSeq() && 当前任务值 === 'next' && width !== 2` 拒绝；删除原 `isSeq() && width !== 2` 对所有序列任务的限制。
  - 切分 `inDim = width - M`、`outDim = M`，`xs` 取前 `inDim` 列、`ys` 取后 `M` 列。
  - 导入成功且当前任务属于 `DIM_TASKS` 时，在 MLP 切换任务为 `regression` 之前，把 `[inDim, outDim]` 写回 `DIM_STORE[当前任务]` 与两个维度输入框（String）；非多维任务不触碰 `DIM_STORE`。序列路径保持任务不变；MLP 路径随后照旧置 `regression` 并 `syncDataControls()`。

- [ ] **Step 1: 写失败测试（新增断言 + 既有 CSV 测试前置设置）**

在既有测试「多维 CSV 导入（3 输入 → 1 输出）」的 `api.parseCSV('a,b,c,y...` 调用前插入一行（仅测试前置设置，断言不改）：

```js
  getEl('data-outdim').value = '1';
```

在 `ui_smoke.js` 末尾追加：

```js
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
```

- [ ] **Step 2: 运行 harness 确认 RED**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 新增 CSV 断言失败（`csv 6-col in multi parses 4→2`、`csv backfills dim boxes 4→2`、`seq csv 5-col…`、`next rejects 3-col…` 等；旧 `parseCSV` 固定 outDim=1 且序列仅允许 2 列），Task 1 与既有断言仍绿；末行 `SOME TESTS FAILED`。

- [ ] **Step 3: 实现 Task 2（`parseCSV`）**

- 在校验列数一致之后、既有 `isSeq() && width !== 2` 之前改为：
  - 取 `const curTask = document.getElementById('data-task').value; const dimTask = DIM_TASKS.includes(curTask); const oEl = document.getElementById('data-outdim');`
  - `let M = 1; if (dimTask) { M = dimClamp(oEl.value, 1); oEl.value = String(M); }`
  - `if (width <= M) { toast(\`CSV 列数(${width})必须大于输出个数(${M})，导入失败\`); return; }`
  - `const inDim = width - M;`
  - `if (inDim > 8) { toast('CSV 输入列数超过上限 8，导入失败'); return; }`
  - `if (isSeq() && curTask === 'next' && width !== 2) { toast('序列预测 (下一步) 仅支持 2 列 CSV；多通道请改选「多维序列」'); return; }`
  - 删除原 `if (isSeq() && width !== 2) ...`。
- 切分改为（替换原 `const outDim = 1, inDim = width - outDim;`）：`const outDim = M, inDim = width - M;`、`data.xs = nums.map(r => r.slice(0, inDim)); data.ys = nums.map(r => r.slice(inDim)); data.inDim = inDim; data.outDim = outDim;`。
- 切分后、分支前执行回填：`if (dimTask) { DIM_STORE[curTask] = [inDim, outDim]; document.getElementById('data-indim').value = String(inDim); oEl.value = String(outDim); }`。注意必须在 MLP 路径 `document.getElementById('data-task').value = 'regression'` 与 `syncDataControls()` 之前执行，确保离开存档读到的是导入维度而非旧框值。
- 其余 MLP/序列后续流程、toast 文案保持不变。

- [ ] **Step 4: 运行 harness 确认 GREEN**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: Task 1 + Task 2 新增断言与既有断言全部 `ok:`，末行 `ALL SMOKE TESTS PASSED`。

- [ ] **Step 5: 提交**

```bash
git add 神经网络模拟器_源码/app.js 神经网络模拟器_源码/ui_smoke.js
git commit -m "feat: CSV 导入输出列数可配置并校验、回填维度"
```

---

### Task 3: 信号图图例开关（SIG 扩展 + 共享图例 + MLP 多变量图接入 + 交互）

**Files:**
- Modify: `神经网络模拟器_源码/app.js`
  - `SIG` 常量、`sigReset`、helpers 约 L773-778
  - 新增 `drawSigLegend(W, groups)`、`sigHidden(key)`、`sigChipAt(p)`、`sigApplyChip(chip)`（放在 `SIG` 辅助函数区 / `drawSigProbe` 附近均可，须在调用前定义或函数声明提升）
  - `drawMultiSignal` 约 L874-948（动态图例/绘图区 top + 隐藏过滤，删除旧静态图例）
  - `cvSig` 事件监听约 L1094-1135（`mousemove`/`mouseleave`/`mousedown`/`dblclick`）
- Test: `神经网络模拟器_源码/ui_smoke.js`（末尾追加 Task 3 断言）

**Interfaces:**
- Consumes: 现有 `SIG.curves`/`sigStroke`/`sigHit`/`sigNearestX`/`sigPrune`/`drawSigProbe`/`sigPos`，`cvSig` 事件与 `ctxS`。
- Produces（Task 4 复用）：
  - `SIG = { curves: [], sel: null, hover: null, probe: null, chips: [], chipHover: null, hidden: new Set(), groups: [] }`。
  - `sigReset()` 清空 `curves`、`chips`、`groups`（保留 `hidden`/`sel`/`probe`）。
  - `sigHidden(key) -> boolean`。
  - `drawSigLegend(W, groups) -> legendBottom:number`：
    - `groups = [{ grp, name, color, items: [{ key, color }] }]`；每帧重写 `SIG.groups = groups.map(g => ({ grp: g.grp, keys: g.items.map(it => it.key) }))` 并 push `SIG.chips`。
    - 布局常量（保证测试点击中心可命中、chip 都在画布内）：`pad = 10`；分类行 `y=4, h=14`，每个分类 chip 宽 `w = 16 + measureText(name).width`，间隔 4，内容为圆角底（悬停 `#e4e4e7`，否则 `#f4f4f5`）、左侧 6×6 色块、文字基线居中；chip 记录 `{ kind:'cat', grp, key:null, id:'cat:'+grp, x, y:4, w, h:14 }`。
    - 分类三态由成员 key 派生：全部可见 → 色块 `g.color`、文字 `#333`；全隐 → 色块 `#d4d4d8`、文字 `#a1a1aa`；部分隐藏 → 色块 `g.color` 以 `globalAlpha=0.45` 绘制、文字 `#a1a1aa`（绘完恢复 `ctxS.globalAlpha = 1`，避免泄漏到曲线绘制）。
    - 变量 chip 从 `vx=10, vy=22` 起，行高 `14`，chip 间 `2`，每项 `w = 14 + measureText(key).width, h = 14`；若 `vx + w > W - pad && vx > pad` 则换行（`vx=10; vy+=14`）。某分类全隐时跳过其所有变量 chip（收起）；混合态仍画（隐藏项色块 `#d4d4d8`、文字 `#a1a1aa`；可见项色块 `it.color`、文字 `#333`；悬停 id 时画 `#f4f4f5` 圆角底）。变量 chip 记录 `{ kind:'var', grp, key:it.key, id:'var:'+it.key, x:vx, y:vy, w, h:14 }`；内容色块 6×6 在 `x+3,y+4`、文字居中在 `x+11, y+7`。
    - 返回值：画过变量 chip 时为 `vy + 14`，否则 `4 + 14`。
  - `sigChipAt(p) -> chip|null`：命中 `SIG.chips` 矩形（含边界）。
  - `sigApplyChip(chip)`：`kind==='cat'` 时查 `SIG.groups`：成员全部可见 → 全部 `SIG.hidden.add`；否则（混合或全隐）→ 全部 `delete`。`kind==='var'` 时切换 `chip.key` 在 `SIG.hidden` 的有无。最后调用 `drawSignal()`。

- [ ] **Step 1: 写失败测试**

在 `ui_smoke.js` 末尾追加：

```js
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
```

- [ ] **Step 2: 运行 harness 确认 RED**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: Task 3 断言失败（`SIG.chips` 尚未存在/为空、无隐藏过滤与 chip 点击处理），Task 1/2 与既有断言仍绿；末行 `SOME TESTS FAILED`。

- [ ] **Step 3: 实现 Task 3**

- `SIG` 扩展为上文结构；`sigReset` 清空 `curves`/`chips`/`groups`；增加 `sigHidden`、`drawSigLegend`、`sigChipAt`、`sigApplyChip`（布局与语义严格按 Interfaces 常量）。
- `drawMultiSignal`：
  - 颜色族/列构造保留；给每个 `c` 先写入 `c.color = FAM[c.kind][c.j % 3]; SIG_COLORS[c.key] = c.color;`（隐藏时也保持注册表）。
  - 归一化范围保持按全部 `cols` 计算（不受隐藏影响），预测范围仍为标签∪预测。
  - 构造三组 `groups`：`in` 名称 `输入` 色 `FAM.in[0]`、`label` 名称 `输出` 色 `FAM.label[0]`、`pred` 名称 `模拟` 色 `FAM.pred[0]`；items 的 key 分别为 `x1..xN`/`y1..yM`/`p1..pM`，色为对应 `c.color`。
  - 在定义 `yOf` 前调用 `const legendBottom = drawSigLegend(W, groups); const top = legendBottom + 3;`；`const pad = 10, bot = 8;` 移到前面；`yOf` 使用动态 `top`。
  - 绘制循环中 `if (sigHidden(c.key)) continue;`（跳过曲线、`sigAdd`、小圆点；仍保留其余可见曲线绘制）；删除旧静态图例循环（原 ~L924-935）。
  - 其余 pred-info / `net.forward(data.xs[m])` / `sigPrune` / `drawSigProbe` / `_drawAll` 保持。
- `cvSig` 事件：
  - `mousemove`：保留 `sigDrag && SIG.sel` 分支不变；其后先 `const ch = sigChipAt(p);` 命中则：
    ```js
    if (ch) {
      cvSig.style.cursor = 'pointer';
      const changed = SIG.chipHover !== ch.id || !!SIG.hover;
      SIG.chipHover = ch.id; SIG.hover = null;
      if (changed) drawSignal();
      return;
    }
    ```
    未命中时若 `SIG.chipHover` 非空则置 `null` 并 `drawSignal()`，再走现有曲线悬停逻辑（该逻辑会按命中设置 `cursor`）。
  - `mouseleave`：清 `SIG.hover` 与 `SIG.chipHover`；若有任一变化则 `drawSignal()`；`sigDrag=false`。
  - `mousedown`：先 `const ch = sigChipAt(p); if (ch) { sigDrag = false; sigApplyChip(ch); return; }`；未命中走现有选中/探针/拖动逻辑。
  - `dblclick`：先 `if (sigChipAt(sigPos(ev))) { ev.preventDefault(); return; }`；未命中保持现有清除 sel/probe 逻辑。
  - keydown/Escape 与 window mouseup 不变。

- [ ] **Step 4: 运行 harness 确认 GREEN**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: Task 1–3 全部断言绿，既有 122 条保持绿，末行 `ALL SMOKE TESTS PASSED`。

- [ ] **Step 5: 提交**

```bash
git add 神经网络模拟器_源码/app.js 神经网络模拟器_源码/ui_smoke.js
git commit -m "feat: 多变量信号图图例开关（分类 + 逐变量）"
```

---

### Task 4: 序列多通道图统一键名（x/p + 蓝系输入）并接入图例开关

**Files:**
- Modify: `神经网络模拟器_源码/app.js`（`drawSeqMulti` 约 L1001-1066）
- Test: `神经网络模拟器_源码/ui_smoke.js`（更新既有 3 条 multiseq 键名断言；`apiCode` 增加 `SIG_COLORS` 导出；末尾追加 Task 4 断言）

**Interfaces:**
- Consumes: Task 3 的 `SIG` 扩展、`drawSigLegend(W, groups)`、`sigHidden(key)`、`sigApplyChip` 与 `cvSig` chip 事件处理；Task 1/2 的维度驱动数据与 `makeSeqSamples`。
- Produces: `drawSeqMulti(sm)`：
  - 输入通道 key `x1..xN`（meta `{ kind:'in' }`，蓝系 `['#3b82f6','#60a5fa','#93c5fd']`），未选中线色 `rgba(59,130,246,.3)`，选中/悬停用 `sigStroke(key, 1)`；输出/模拟通道 key `p1..pM`（meta `{ kind:'pred' }`，琥珀系 `['#f59e0b','#fbbf24','#fde68a']`，`sigStroke(key, 2)`）；标签虚拟 key `y1..yM`（绿系 `['#22c55e','#4ade80','#86efac']`，仅用于图例/显隐，不 `sigAdd`）；不再使用 `raw*`/`pred*` 多通道键名。
  - 每帧调用 `drawSigLegend(W, groups)` 得到 `legendBottom`，绘图区 `top = legendBottom + 3`；窗口高亮矩形 `fillRect(minX, top, width, H - top - 8)`，`yOf = (c, v) => H - 8 - (v - c.mn) / c.span * (H - top - 8)`。
  - 隐藏过滤：`x*` 隐藏不画线/不 `sigAdd`；`p*` 隐藏不画线/不 `sigAdd`；`y*` 隐藏不画标签绿散点；各通道范围仍按 全部标签∪预测 计算（不受显隐影响）。`pred-info` 文案保持现状（逐输出通道 `y${m+1} 预测=…/目标=…`，含已选后缀）。

- [ ] **Step 1: 写失败测试（更新既有键名断言 + 新断言）**

更新 `ui_smoke.js` 中既有 multiseq 断言：

```js
  assert(sk.includes('x1') && sk.includes('x2') && sk.includes('p1') && sk.includes('p2'), 'seq multi view keys x1-2/p1-2');
  assert(!sk.includes('raw') && !sk.includes('pred') && !sk.includes('raw1') && !sk.includes('pred1'), 'seq multi view does not reuse old keys');
```

以及 sine 单通道断言：

```js
  assert(sk2.includes('raw') && sk2.includes('pred') && !sk2.includes('x1') && !sk2.includes('p1'), 'sine keeps single-channel keys');
```

在 `apiCode` 的 `get SIG(){return SIG},` 后加：

```js
  get SIG_COLORS(){return SIG_COLORS},
```

文件末尾追加：

```js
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
```

- [ ] **Step 2: 运行 harness 确认 RED**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 更新后的 multiseq 键名断言与 Task 4 新断言失败（当前 `drawSeqMulti` 仍用 `raw*`/`pred*`、无图例），Task 1–3 其余断言绿；末行 `SOME TESTS FAILED`。

- [ ] **Step 3: 实现 Task 4（`drawSeqMulti`）**

- 保留 `pred = seq.forwardSeq(sm.x, true)`、`nIn`/`nOut`、`series`、`sxIdx`、`mkScale`；配色常量为输入蓝系 `IN_COLORS`、输出绿系 `LABEL_COLORS`、预测琥珀系 `PRED_COLORS`（均与 MLP 多变量图一致）。
- 在 `yOf` 与窗口高亮前构造 `groups`（`in`/`label`/`pred` 分类名 `输入`/`输出`/`模拟`；items 分别为 `x1..xN` 蓝系、`y1..yM` 绿系、`p1..pM` 琥珀系，色族内按 `j % 3`），调用 `const legendBottom = drawSigLegend(W, groups); const top = legendBottom + 3;`。
- 窗口高亮 `fillRect(Math.min(winLo, winHi), top, Math.max(2, Math.abs(winHi - winLo)), H - top - 8)`；`yOf` 使用 `H - top - 8` 作为绘图高度。
- 预先写 `SIG_COLORS['x'+(k+1)] = IN_COLORS[k % 3]`（k=0..nIn-1）与 `SIG_COLORS['p'+(m+1)] = PRED_COLORS[m % 3]`（m=0..nOut-1），保证隐藏/显隐后注册表一致。
- 输入循环：`key = 'x' + (k + 1)`；`if (sigHidden(key)) continue;`；`sigAdd(key, pts, { kind: 'in' })`；选中/悬停 `sigStroke(key, 1)`，否则淡蓝 `rgba(59,130,246,.3)` 1px 描边。
- 输出循环：`yKey = 'y' + (m + 1)`、`pKey = 'p' + (m + 1)`；`sc = mkScale(sm.y.map(r => r[m]).concat(pred.map(r => r[m])))`；若 `!sigHidden(pKey)` 画预测线并 `sigAdd(pKey, ..., { kind: 'pred' })`、`sigStroke(pKey, 2)`；若 `!sigHidden(yKey)` 画标签绿散点（`rgba(34,197,94,.9)`）。注意即使两者都隐藏仍计算 `sc`（范围不随显隐变化）。
- `pred-info`、`sigPrune`、`drawSigProbe`、`_drawAll` 保持不变；更新函数头中文注释，不再提 `raw1../pred1..`。

- [ ] **Step 4: 运行 harness 确认 GREEN**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 全部新增与既有断言 `ok:`，末行 `ALL SMOKE TESTS PASSED`。

- [ ] **Step 5: 提交**

```bash
git add 神经网络模拟器_源码/app.js 神经网络模拟器_源码/ui_smoke.js
git commit -m "feat: 序列多通道图统一 x/p 键名并接入图例开关"
```

---

### Task 5: 重建单文件产物 + 最终验证

**Files:**
- Modify: `神经网络模拟器.html`（仅由构建脚本生成）

**Interfaces:**
- Consumes: Task 1–4 源码与 harness。
- Produces: 仓库根可执行单文件产物 `神经网络模拟器.html`（内容与源码一致）。

- [ ] **Step 1: 最终跑源码 harness**

Run: `node 神经网络模拟器_源码/ui_smoke.js`
Expected: 末行 `ALL SMOKE TESTS PASSED`，退出码 0。

- [ ] **Step 2: 构建产物**

Run:
```bash
cd 神经网络模拟器_源码 && python3 build.py && mv 神经网络模拟器.html ../ && chmod +x ../神经网络模拟器.html
```
Expected: `build.py` 退出码 0（内部 `node --check` 通过），根目录 `神经网络模拟器.html` 权限可执行（755）。

- [ ] **Step 3: 检查产物并提交**

Run:
```bash
git status --short
git diff --summary
grep -c 'row-indim' 神经网络模拟器.html
```
Expected: 仅 `神经网络模拟器.html` 被修改；`git diff --summary` 不出现 mode change（仍为 100755）；`grep` 计数 ≥1。

```bash
git add 神经网络模拟器.html
git commit -m "build: 重建单文件产物（自定义维度与信号图图例开关）"
```

- [ ] **Step 4: 最终检查**

Run: `git status --short && git log --oneline -5`
Expected: 工作区干净，最近提交依次为 Task 5→Task 1 的中文提交信息。



