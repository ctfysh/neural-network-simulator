# 自定义输入/输出个数 — 设计文档

日期：2026-12-28
状态：已确认（实现计划见 `2026-12-28-custom-dims.md`）

## 目标

1. 「多维回归」与「多维序列」从固定 3→2 / 2→2 升级为任意 N→M（N、M ∈ 1..8，默认维度与现状一致）。
2. CSV 导入支持多输出：复用数据面板的「输出个数」框，最后 M 列为输出、其余列为输入；序列模式放开「仅 2 列」限制。
3. 其他任务语义不变：回归 1→1、二分类 2→1、序列预测（next）/序列拟合（sine）1→1。

## 非目标（不做）

- 不新增任务类型（下拉菜单仍 6 项；「多维回归 (3→2)」「多维序列 (2→2)」改名为「多维回归 (N→M)」「多维序列 (N→M)」）。
- 不做「任意任务都改维度」——固定任务保持固定维度（避免回归/二分类语义被破坏）。
- 不改序列主画布示意图（`drawSeq` 仍是单 `x_t`/`y_t` 示意，沿用上一轮 YAGNI 决定）；不改 `drawSignal` 的 1→1 散点视图与 `drawSeqSignal` 的单通道路径（≤3 条曲线，不加图例开关）。多变量图的图例开关见「信号图图例开关」一节（本轮并入）。
- 不改训练/损失/网络构建（`buildNetwork`、`buildFromArch`、`seq.build`、`oneEpoch` 已按数据维度通用）；MLP 主画布 `autoLayout` 已通用。
- 不做按输出通道的独立激活函数配置，不做 CSV 输出列位置选择（固定取最后 M 列）。

## 方案选择

| 方案 | 内容 | 结论 |
|---|---|---|
| A | 升级「多维回归 / 多维序列」为可配置维度任务；CSV 复用「输出个数」框 | **已选**（用户确认）：不增加菜单项、默认维度向后兼容、MLP 与序列一起补齐 |
| B | 新增「自定义回归 (N→M)」「自定义序列 (N→M)」两个任务 | 未选：菜单 8 项，「自定义」与「多维」语义重叠 |
| C | 只加数字框，不扩 CSV | 未选：CSV 仍无法自定义输出个数，只完成一半 |

## 交互设计

数据面板「任务类型」行下方新增两行（复用 `.row` 样式，`style.css` 零改动）：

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

- **可见性**：仅当任务为 `multi` 或 `multiseq` 时两行显示（`display: flex`），其余任务隐藏（`display: none`），由 `syncDataControls()` 控制（与 `row-fn` / `row-noise` 同一模式）。
- **按任务记忆维度**：
  - 模块常量 `DIM_TASKS = ['multi', 'multiseq']`；`DIM_STORE = { multi: [3, 2], multiseq: [2, 2] }`。
  - 切到某个多维任务时，把 `DIM_STORE[该任务]` 填回两个输入框；初始即默认 3/2（回归）与 2/2（序列）。
  - `syncDataControls()` 内用 `let dimShownTask = null` 记录当前显示维度的任务：
    - **离开时存档**（覆盖 `data-task.onchange` 与 `setNetType` 两条离开路径，包括「改了框但没点生成」的情况）：若 `dimShownTask` 是某个多维任务且新任务 `v !== dimShownTask`，先 `DIM_STORE[dimShownTask] = readTaskDims(dimShownTask)`（读框、夹紧并写回框）。
    - **进入/切换时填框**：若新任务 `v` 是多维任务且 `v !== dimShownTask`，把 `DIM_STORE[v]` 填回两个输入框。
    - 两者之后 `dimShownTask = DIM_TASKS.includes(v) ? v : null`。同一任务重复调用 `syncDataControls()`（如 `genData` 开头）时 `dimShownTask === v`，既不存档也不覆写，用户输入不被覆盖。
  - 每次 `genData` 读取维度后（`readTaskDims`）同样把夹紧后的维度回写 `DIM_STORE[当前任务]` 与输入框。
  - `data-task.onchange` 不需要额外存档代码（`syncDataControls()` 已完成）。
- **取值与夹紧**：
  - `dimClamp(v, dflt)`：`Math.round(+v)`，非有限数回退 `dflt`，夹到 `[1, 8]`。
  - 读取函数 `readTaskDims(task)`：读两个框 → 夹紧 → 把夹紧后的值写回输入框 → 存 `DIM_STORE[task]` → 返回 `[inDim, outDim]`。
- **任务标签**：`<option value="multi">多维回归 (N→M)</option>`、`<option value="multiseq">多维序列 (N→M)</option>`。
- **数据面板底部提示文字**改为（保持一行提示，说明维度框与 CSV 的关系）：
  `CSV 格式：每行 x,y（回归）或 x1,x2,...,label。多维回归/多维序列下「输出个数」即 CSV 输出列数（取最后 M 列），其余列为输入；其他任务 CSV 输出固定 1 列。`

## 数据生成（`app.js` `genData`）

### 多维回归（value=`multi`，仅 MLP，可配置 N→M）

- 开头 `const [nIn, nOut] = readTaskDims('multi'); data.inDim = nIn; data.outDim = nOut;`
- 每样本：`x_k ~ U(-2, 2)`（k = 0..N-1），样本数 n 不变。
- 每个输出 j（0-based）：
  - `a = Math.floor(j / 2) % N`（每两个输出共用一组输入起点）
  - j 为偶数：`b = N > 1 ? (a + 1) % N : a`；`y_j = sin(x_a) + 0.5·x_b + ε`
  - j 为奇数：`b = (a + 2) % N`；若 `b === a && N > 1` 则 `b = (a + 1) % N`；`y_j = 0.4·x_a + 0.6·x_b + ε`
- 噪声 `ε ~ N(0, noise)`（`randn() * noise`），同现状。
- **默认 3→2 时与现状逐字一致**：j=0 → a=0,b=1：`sin(x1) + 0.5x2`；j=1 → a=0,b=2：`0.4x1 + 0.6x3`。
- 示例：4→3 → y1=sin(x1)+0.5x2、y2=0.4x1+0.6x3、y3=sin(x2)+0.5x3。

### 多维序列（value=`multiseq`，仅序列，可配置 N→M）

- 开头维度：`if (task === 'multiseq') { [data.inDim, data.outDim] = readTaskDims('multiseq'); } else { data.inDim = 1; data.outDim = 1; }`
- 段切分与现状一致：`nSeq = Math.max(1, Math.round(n / 20))`；每段 `len = Math.max(12, Math.floor(Math.max(40, n) / nSeq))`。
- 每段随机相位 `φ_k ~ U(0, 2π)`（k = 0..N-1）；频率 `f_0 = 0.3`，`f_k = 0.13 / k`（k ≥ 1）。
  - 输入通道：`c_k(t) = sin(f_k · t + φ_k)`。
  - 2→2 时：c1 = sin(0.3t + φ0) 与现状逐字一致；c2 由现状的 `cos(0.13t + φ₂)` 写作 `sin(0.13t + φ₂)`（随机相位平移 π/2，分布等价，不单独保留 cos 特例）。
- 每个输出 m（0-based）：
  - `a = Math.floor(m / 2) % N`
  - m 为偶数：`y_m(t) = sin(f_a · (t + 1) + φ_a) + ε`（a 通道的下一步，时序依赖）
  - m 为奇数：`b = N > 1 ? (a + 1) % N : a`；`y_m(t) = 0.5·c_a(t) + 0.5·c_b(t) + ε`（瞬时混合）
- **默认 2→2 时 y1、y2 与现状一致**：m=0 → a=0：sin(0.3(t+1)+φ0)；m=1 → a=0,b=1：0.5c1+0.5c2。
- 噪声两个输出都加 `randn() * noise`（同现状）。

## `makeSeqSamples`（维度驱动）

- 样本分支条件由 `ts === 'multiseq'` 改为 `multi`（`const multi = data.inDim > 1 || data.outDim > 1`，已有此变量）：
  - `if (multi)`：整行切片（原 multiseq 分支原样搬入）：`per = data.nSeq ? Math.max(4, Math.floor(data.xs.length / Math.max(1, data.nSeq))) : 1`；`for (s = 0; s + T <= data.xs.length; s += per)` push `{ x: data.xs.slice(s, s + T), y: data.ys.slice(s, s + T), start: s }`。
  - `else if (ts === 'next')`：现有分支逐字保留。
  - `else`：现有 sine 分支逐字保留。
- `seq.series` / `seq.targetSeries` 的 `multi` 条件式不变（已存在）。
- 效果：
  - 任意多列 CSV 导入序列模式都能正确切窗（不再依赖任务名是 `multiseq`）；
  - 1→1 的自定义 multiseq（multi=false）走 `else` 分支（sine 式逐点滑窗，`per` 由 `nSeq` 决定），与单通道信号图一致；
  - 现有 next / sine / multiseq 的样本结构逐字不变。
- 空回退样本行宽逻辑不变（上一轮已按 `inDim`/`outDim` 构造）。

## CSV 导入（`parseCSV`）

- 输出列数 M 的决定：
  - 当前任务值为 `multi` 或 `multiseq`（两框可见）时：`M = dimClamp(outdim.value, 1)`，并把夹紧值写回输入框；
  - 否则 `M = 1`（与现状一致）。
- 校验（顺序）：
  1. 现有全部校验保留（空、非数字、列数一致、至少 2 列）。
  2. **新增**：`width <= M` → `toast(\`CSV 列数(${width})必须大于输出个数(${M})，导入失败\`)` 并 `return`（不改动现有数据）。
  3. **新增**：`inDim = width − M > 8` → `toast('CSV 输入列数超过上限 8，导入失败')` 并 `return`（**我的裁决**：CSV 与面板同受 1..8 维度上限约束，避免 20 节点挤爆画布/图例；补这一条后导入后的维度总能原样回填面板）。
  4. **新增**（序列 `next` 任务，**我的裁决**）：`isSeq() && 当前任务值 === 'next' && width !== 2` → `toast('序列预测 (下一步) 仅支持 2 列 CSV；多通道请改选「多维序列」')` 并 `return`。理由：`next` 的语义是「x_t → x_{t+1}」且信号图/提示文案都按此写死；多列 CSV 的逐点对齐会与 `next` 语义冲突，拒绝比默默改变语义更诚实。
  5. **删除**序列模式对 `sine`/`multiseq` 的 `width !== 2` 限制（`next` 由第 4 条单独限制）。
- 切分：`inDim = width − M`，`outDim = M`；`xs = 前 inDim 列`，`ys = 后 M 列`（`data.xs = nums.map(r => r.slice(0, inDim))`、`data.ys = nums.map(r => r.slice(inDim))`）。
- **导入成功后回填维度**（**我的裁决**）：若当前任务是多维任务（`DIM_TASKS.includes(当前任务)`），把导入的 `[inDim, outDim]` 同步写回 `DIM_STORE[当前任务]` 和两个输入框（在 MLP 路径切换任务下拉之前执行）。效果：
  - 序列 `multiseq` 导入 6 列 4→2 CSV 后面板显示 4→2，再点「随机生成数据」按 4→2 重新生成（而不是旧的 2→2）；
  - MLP `multi` 导入 6 列 4→2 CSV 后 `DIM_STORE.multi` 记为 4→2（随后任务下拉置 `regression`、两框隐藏，行为同现状）；下次选回「多维回归」时框显示 4→2；
  - 非多维任务导入（M 固定 1）不回填、不触碰 `DIM_STORE`。
- MLP 后续流程不变：`data.task = 'regression'`、select 置 `regression`、`syncDataControls()`、toast、维度不匹配时 `buildNetwork()`、`drawSignal()`。
- 序列后续流程不变：`data.task = 当前 select 值`、`data.nSeq = 0`、`buildNetwork()`（内部 `makeSeqSamples` 走维度驱动分支）、toast、`drawSignal()`。
- 说明：MLP 导入后任务下拉置 `regression`（两框隐藏），数据维度仍是 CSV 的 N→M，网络/图表按数据维度工作（与现状对 3→1 CSV 的行为一致）。要导入下一份多输出 CSV，需先选回「多维回归 / 多维序列」。
- 序列各任务下的 CSV 维度语义（**我的裁决**，统一为「逐点对齐」）：
  - `multiseq`：M 取输出个数框，任意 `M < width ≤ M+8` → 多通道/单通道按维度自动选视图；
  - `sine`：M=1（框隐藏）；`width=2` → 1→1 单通道（现状）；`width>2` → 多通道逐点对齐（`makeSeqSamples` 维度驱动，走 `multi` 分支，`drawSeqMulti` 绘制，`seq.task` 仍为 `sine`，与单通道 `sine` 的逐点语义一致）；
  - `next`：仅 `width=2`（1→1；`makeSeqSamples` 走 `next` 分支的下一步移位，现状不变）。

## 顺带修复：`setNetType` 在 seq→seq 切换时误重置 multiseq 任务

- 现状 `app.js` `setNetType` 内：
  ```js
  if (s) {
    if (task.value !== 'next' && task.value !== 'sine') { task.dataset.prev = task.value; task.value = 'sine'; }
  } else if (task.value === 'next' || task.value === 'sine') { task.value = task.dataset.prev || 'regression'; }
  ```
  这段对所有 `s` 分支都执行，导致 RNN→LSTM 等 seq→seq 切换时 multiseq 被改回 sine。
- 修法：
  - 提取模块常量 `const SEQ_TASKS = ['next', 'sine', 'multiseq'];`（`syncDataControls` 的 `seqOnly` 改用它，内容不变）。
  - `setNetType` 改为仅 `s !== wasSeq` 时切换任务：
    ```js
    if (s !== wasSeq) {
      if (s) {
        if (!SEQ_TASKS.includes(task.value)) { task.dataset.prev = task.value; task.value = 'sine'; }
      } else if (SEQ_TASKS.includes(task.value)) {
        task.value = task.dataset.prev || 'regression';
      }
    }
    ```
  - seq→seq：任务保持（multiseq 保持 multiseq；sine/next 保持），`buildNetwork()` 保留数据与维度。
- 现有断言兼容性检查：MLP（binary）→ rnn 时 task='binary' 不在 SEQ_TASKS → prev='binary'、value='sine'（现有断言 `task switched to sine, prev saved binary` 保持绿）。

## 信号图图例开关（本轮并入，用户选定方案 3：分类开关 + 逐变量开关）

### 适用范围
- 仅两张多变量图：MLP 多变量 `drawMultiSignal`、序列多通道 `drawSeqMulti`。
- 1→1 散点图（`drawSignal`）与单通道序列图（`drawSeqSignal`）不变、无图例开关（`SIG.chips` 为空）。

### 颜色族统一
- 两张多变量图统一：**输入 = 蓝系** `['#3b82f6','#60a5fa','#93c5fd']`（族内 j%3）、**输出/标签 = 绿系** `['#22c55e','#4ade80','#86efac']`、**模拟 = 琥珀系** `['#f59e0b','#fbbf24','#fde68a']`。
- 变化点：`drawSeqMulti` 的输入线由绿系改为蓝系（与 MLP 多变量图及图例一致）；单通道序列图（raw 绿）不变。
- 隐藏状态不影响每变量归一化（各变量独立 min-max；隐藏只少画曲线，其余曲线不跳动、坐标不变）。

### 键名统一（用户确认）
- 两张多变量图统一使用同一套键名：输入 `x1..xN`、输出/标签 `y1..yM`、模拟 `p1..pM`。
- 变化点：`drawSeqMulti` 的输入通道由 `raw1..rawN` 改名为 `x1..xN`，模拟通道由 `pred1..predM` 改名为 `p1..pM`（图例 chip、选中提示 `已选：x1 / p1`、`SIG_COLORS`、`SIG.hidden` 判定与测试断言全部使用新名）。
- 单通道序列图（1→1）仍用 `raw` / `pred` 不变；1→1 散点图仍用 `real` / `pred` 不变。
- `ui_smoke.js` 中 multiseq 的既有键名断言（`raw1/raw2/pred1/pred2`）随本次改名同步更新为 `x1/x2/p1/p2`，其余既有断言不删改。

### 状态模型（`SIG` 扩展）
- `const SIG = { curves: [], sel: null, hover: null, probe: null, chips: [], chipHover: null, hidden: new Set(), groups: [] };`
  - `SIG.hidden`：被隐藏的「项 key」集合（如 `x1`、`y2`、`p1`；两张多变量图共用同一套 key）。会话级保持：训练每轮重绘、重新生成数据、切换视图/任务都不清空；刷新页面重置（不写 localStorage）。
  - `SIG.chips`：本帧可点击图例项矩形 `{ kind: 'cat' | 'var', grp, key, id, x, y, w, h }`（`id` = `'cat:in'` / `'var:x1'`，供悬停高亮比对）。
  - `SIG.groups`：本帧分类 → 成员 key 映射 `[{ grp, keys: [...] }]`，供分类开关判断当前是否「全可见」。
  - `SIG.chipHover`：当前悬停的图例项 id（或 null）。
- `sigReset()` 清空 `SIG.curves` 与 `SIG.chips`（保留 `hidden` / `sel` / `probe`，与现状语义一致）；两张多变量图每帧重画图例时会重新填 `SIG.chips` / `SIG.groups`。
- 可见性判定：`sigHidden(key) = SIG.hidden.has(key)`。隐藏的曲线不绘制、不 `sigAdd`（因此不参与 `sigHit` 命中/悬停/选择/探针）；`sigPrune()` 现有机制会自动清掉被隐藏曲线的 `SIG.sel` / `SIG.probe`。
- 分类状态（由成员 key 派生，不单独存布尔）：
  - 全可见：分类 chip 着族色、文字深灰；
  - 全隐藏：色块灰色 `#d4d4d8`、文字浅灰 `#a1a1aa`；
  - 部分隐藏（混合）：色块族色半透明（globalAlpha 0.45）、文字浅灰。
- 点击语义：
  - **分类 chip**：若该分类成员**全部可见** → 全部加入 `SIG.hidden`（隐藏整类）；否则（混合或全隐）→ 从 `SIG.hidden` 移除该分类全部成员（恢复整类可见）。
  - **变量 chip**：切换该 key 在 `SIG.hidden` 中的有无。
  - 每次切换后 `drawSignal()` 重画（图例行数随可见变量数变化，见布局）。
- 分类与 key 定义（两图统一）：
  - `drawMultiSignal`：输入 `in` → `x1..xN`；输出 `label` → `y1..yM`；模拟 `pred` → `p1..pM`。
  - `drawSeqMulti`：输入 `in` → `x1..xN`；输出 `label` → `y1..yM`（虚拟 key，仅用于标签散点显隐与图例，不 `sigAdd`）；模拟 `pred` → `p1..pM`。
  - 分类中文名：`输入` / `输出` / `模拟`。

### 图例绘制（共享助手 `drawSigLegend(W, groups)`）
- 入参 `groups = [{ grp, name, color, items: [{ key, color }] }]`；返回图例底部 y（即占用高度）。
- **第 1 行**：3 个分类 chip（`● 输入` `● 输出` `● 模拟`），小圆角胶囊（浅底 `#f4f4f5`，悬停 `#e4e4e7`），左侧 6×6 色块（状态见上）+ 文本 9.5px；记录 `kind:'cat'` chip 矩形。
- **第 2 行起**：逐变量 chip（`● x1` 等，色块 = 该曲线颜色；隐藏项灰色 + 文字浅灰），从 `pad=10` 起水平排布，**超 `W − 10` 自动换行**（行高 14px，chip 间 2px），不再像现状那样截断丢弃。记录 `kind:'var'` chip 矩形。
  - 某分类**全部隐藏**时，其逐变量 chip **收起不画**（省出绘图区高度；其状态在 `SIG.hidden` 中保留，点分类 chip 恢复整类时重新出现）。
  - 混合状态时逐变量 chip 正常显示（隐藏的个别变量灰显），可逐项恢复。
- 图例文本基线/定位与现有风格一致（`textBaseline 'middle'`、9.5px、`textAlign 'left'`）。
- 两张多变量图在绘图前调用助手，得到 `legendBottom`，绘图区顶边 `top = legendBottom + 3`（原 `drawMultiSignal` 的 `top=16` 改为动态；`drawSeqMulti` 原无图例，新增同样顶部预留：窗口高亮矩形改为 `y = top, 高 = H − top − 8`，`yOf` 映射范围 `top..H−8`）。
- 记录 `SIG.groups`（分类 → 成员 key），供点击判定。

### 绘制接入（`drawMultiSignal` / `drawSeqMulti`）
- 用 `SIG.hidden` 过滤：
  - `drawMultiSignal`：跳过隐藏 key 的曲线绘制与 `sigAdd`（含小圆点）。
  - `drawSeqMulti`：隐藏的 `x*` 不画线/不 `sigAdd`；隐藏的 `p*` 不画线/不 `sigAdd`；隐藏的 `y*` 不画该通道标签散点（该通道预测线范围仍按 标签∪预测 归一化，不随显隐变化）。
- 其余逻辑（pred-info 文案、探针绘制、`sigPrune` / `drawSigProbe` / `_drawAll()` 收尾）不变；pred-info 文字仍列全部变量原始值（不随显隐裁剪）。

### 交互接入（`cvSig` 事件）
- 新增助手 `sigChipAt(p)`：遍历 `SIG.chips` 判断点是否在矩形内，返回 chip 或 null；`sigApplyChip(chip)`：按上面点击语义更新 `SIG.hidden` 并 `drawSignal()`。
- `mousedown`：先 `sigChipAt(p)`；命中 → `sigApplyChip` 并 `return`（不改变选中、不启动拖动 `sigDrag`）。未命中 → 走现有逻辑。
- `mousemove`：拖动分支（`sigDrag && SIG.sel`）不变；否则先判 chip：命中 → `cursor='pointer'`，`SIG.chipHover` 变化则 `drawSignal()`，`return`；未命中 → 清 `chipHover`（变化时重画）后走现有悬停命中。
- `mouseleave`：连同现有 `SIG.hover` 一起清 `SIG.chipHover`。
- `dblclick`：若命中 chip 直接 `return`（避免双击图例误触发「取消选中/探针」）。
- `sigNearestX` 无需改动（隐藏曲线的 `SIG.sel` 已被 `sigPrune` 清掉）。

## 涉及文件

- `神经网络模拟器_源码/index.html`：两个 option 文案、两行数字框、底部提示文字。
- `神经网络模拟器_源码/app.js`：
  - 维度可配置：`SEQ_TASKS` 常量、`DIM_TASKS`/`DIM_STORE`/`dimClamp`/`readTaskDims`、`syncDataControls`（可见性 + 离开存档/进入填框）、`genData`（multi/multiseq 通用化）、`makeSeqSamples`（multi 分支）、`parseCSV`（输出列数 + 校验 + 导入回填维度 + 放开序列多列）、`setNetType`（seq→seq 修复）。
  - 图例开关：`SIG` 扩展（`chips`/`chipHover`/`hidden`/`groups`）、`sigReset`、`drawSigLegend` 共享助手、`drawMultiSignal`/`drawSeqMulti` 接入图例与隐藏过滤、`sigChipAt`/`sigApplyChip`、`cvSig` 的 `mousedown`/`mousemove`/`mouseleave`/`dblclick` 接入；`drawSeqMulti` 输入/模拟键名改 `x1..xN`/`p1..pM` 且输入线改蓝系。
- `神经网络模拟器_源码/ui_smoke.js`：infra 补 `data-indim='3'`、`data-outdim='2'` 初始值（`getEl` 自建元素 value 为空，需显式设置）；multiseq 既有键名断言随改名同步更新（`raw1/raw2/pred1/pred2` → `x1/x2/p1/p2`）；既有「多维 CSV 导入（3 输入 → 1 输出）」测试（原 ~L414）在导入前把 `data-outdim` 设为 `'1'`（CSV 输出列数改为读输出框后，`multi` 默认 2 会把 4 列 CSV 切成 2→2；只改测试前置设置、不改断言）；末尾新增断言（见下）。其余既有断言零删改。
- `nn.js` / `editor.js` / `style.css`：零改动。
- `神经网络模拟器.html`：由 build.py 重建（收尾任务）。

## 测试（smoke harness，先 RED 后 GREEN）

1. **默认兼容**：现有 122 条断言保持绿（multi 3→2、multiseq 2→2 等）；其中 multiseq 键名断言随统一命名同步更新为 `x1/x2/p1/p2`，既有 3→1 多维 CSV 测试导入前把 `data-outdim` 置为 `'1'`（断言不变）。
2. **维度框可见性**：`multi` / `multiseq` → `row-indim` 与 `row-outdim` 的 `display === 'flex'`；`regression` / `binary` / `next` / `sine` → `display === 'none'`。
3. **multi 4→3**：设 `data-indim=4`、`data-outdim=3`；`genData` 后 `inDim=4`/`outDim=3`、行宽 4/3、`net` 4→3、`SIG.curves` key 含 `x1..x4/y1..y3/p1..p3`（10 条）、公式抽查（`y1 ≈ sin(x1)+0.5x2`、`y2 ≈ 0.4x1+0.6x3`、`y3 ≈ sin(x2)+0.5x3`，容差 0.5）、`oneEpoch(0.05)` 有限、`drawSignal` 不崩。
4. **维度夹紧**：设 `data-indim=99`、`data-outdim=-2` → `genData` 后 `inDim=8`/`outDim=1`，且两个输入框被写回 `'8'`/`'1'`。
5. **维度记忆**：`multi` 设 4/3 生成 → `taskEl.value = 'multiseq'; api.genData()`（`genData` 开头 `syncDataControls` 完成离开存档 + 进入填框）后框显示 2/2 → `taskEl.value = 'multi'; api.genData()` 后框显示 4/3。
6. **multiseq 3→4**：`setNetType('lstm')`、选 `multiseq`、框 3/4、`genData` → `inDim=3`/`outDim=4`、样本行宽 3/4、`forwardSeq` 末步长度 4、`SIG.curves` key 含 `x1..x3/p1..p4`（不含 `raw*`/`pred*`）、`pred-info` 含 `y4`、`oneEpoch(0.05)` 有限、`drawSignal` 不崩。
7. **multiseq 1→1**：框 1/1 → `inDim=1`/`outDim=1`、单通道 key（含 `raw`/`pred`，不含 `x1`/`p1`）、`drawSignal` 不崩。
8. **CSV 多输出（MLP）**：task `multi` + `data-outdim=2`；导入 6 列（4 输入 + 2 输出）CSV → `inDim=4`/`outDim=2`、`net` 4→2、`SIG.curves` key 含 `x4`/`y2`/`p2`。
9. **CSV 非法列数/上限**：task `multi` + `data-outdim=2`，导入 2 列 CSV → 被拒，`data.inDim`/`outDim` 保持导入前值；导入 12 列 CSV（inDim=10 > 8）→ 被拒，数据不变。
10. **CSV 多输出（序列）**：`setNetType('lstm')`、选 `multiseq`、`data-outdim=2`，导入 4 列（2→2）CSV → `data` 2→2、`seq.samples` 行宽 2、key `x1/x2/p1/p2`；再验证任务为 `sine`（框隐藏、M=1）时导入 3 列（2→1）CSV → 序列多通道视图 key 含 `x1`/`x2`/`p1`（`makeSeqSamples` 维度驱动，不依赖任务名）；任务为 `next` 时导入 3 列 CSV → 被拒，数据不变。
11. **CSV 导入回填维度**：`multiseq` 下导入 5 列（3→2）CSV → 两框写回 `'3'`/`'2'`，随后 `genData` 生成 3→2；`multi` 下导入 6 列（4→2）CSV 后切回 `multi`（若任务已被置为 regression 则选回）→ 框显示 4/2。
12. **setNetType seq→seq**：`multiseq` 选中时 `setNetType('rnn')` → `setNetType('lstm')` 后 `data-task` 仍为 `multiseq`，`seq.kind==='lstm'` 且维度保留。
13. **离开多维任务时未生成的框值也记住**：`multi` 设 5/4 但不点生成 → `setNetType('rnn')` → `setNetType('mlp')` 后任务恢复 `multi`，框仍为 5/4。
14. **固定任务不回归**：`regression`/`binary`/`next`/`sine` 的维度、视图 key 不变（由现有断言覆盖）。
15. **图例 chip 结构（MLP）**：`multi` 3→2 绘制后 `SIG.chips` 含 3 个 `kind:'cat'`（`in`/`label`/`pred`）与 7 个 `kind:'var'`（`x1..x3,y1..y2,p1..p2`），全部落在画布内（`0<x<W`、`0<y<H`），`SIG.groups` 三组的 key 正确。
16. **逐变量开关（真实点击路径）**：取 `var:x1` chip 中心，用 `getEl('cv-signal').fire('mousedown', { clientX: cx, clientY: cy })` 点击 → `SIG.curves` 无 `x1`、仍有 `x2/x3/y*/p*`，`SIG.hidden.has('x1')`，`SIG.sel === null`；再点同一 chip → `x1` 恢复且 `SIG.hidden` 不含 `x1`。
17. **分类开关**：点 `cat:in` chip → `SIG.curves` 不含任何 `x*`（仍含 `y*/p*`），`SIG.chips` 中不再出现 `x*` 变量 chip（收起）；再点 `cat:in` → `x*` 曲线与变量 chip 全部恢复。
18. **混合态与选中剪枝**：先隐藏 `x1`（点 `var:x1`），再点 `cat:in` → 因非全可见，恢复 `in` 全可见（`SIG.hidden` 不含任何 `x*`）；设 `SIG.sel='x2'` 并置 `SIG.probe`，点 `cat:in` → `x*` 全部隐藏且 `SIG.sel === null && SIG.probe === null`。
19. **显隐状态跨重绘保持**：隐藏 `p1` 后 `api.genData(); api.drawSignal()` → `SIG.curves` 仍无 `p1`（`p2` 在）；隐藏 `pred` 类后重画仍无 `p*`；测试末尾清空 `SIG.hidden` 恢复现场。
20. **序列多通道图例**：`multiseq` 2→2 绘制后 `SIG.chips` 含 3 个 `cat`（`in`/`label`/`pred`）与 6 个 `var`（`x1/x2/y1/y2/p1/p2`）；点 `var:x1` → `SIG.curves` 不含 `x1`、仍含 `x2/p1/p2`；点 `cat:pred` → `SIG.curves` 无 `p1/p2`；点 `cat:label` → `SIG.hidden` 含 `y1`、`y2` 且 `drawSignal()` 不崩；`x1` 颜色为蓝系 `#3b82f6`（`SIG_COLORS.x1`）。
21. **1→1 视图无 chip**：`regression` 与单通道 `sine` 绘制后 `SIG.chips.length === 0`。
