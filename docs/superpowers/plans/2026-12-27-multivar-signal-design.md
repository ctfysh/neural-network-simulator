# 多维输入输出与多变量信号图 — 设计文档（简版）

## 目标
1. 新增两个内置生成任务：MLP「多维回归」（3 输入 → 2 输出）、序列「多维序列」（2 通道输入 → 2 通道输出）。
2. 「信号与预测」小图新增多变量视图：横轴 = 样本编号（序列 = 时间步），每个变量一条曲线，按 输入 / 标签 / 模拟 三类展示；各变量独立归一化叠加，悬停/探针显示原始值。
3. 1→1 任务保留现有散点视图（按维度自动切换，已确认）。
4. CSV 导入的多维数据自动走新视图（维度规则，与任务无关）。

## 数据生成（app.js genData）
### 多维回归（value=multi，仅 MLP）
- x1, x2, x3 ~ U(-2, 2)；inDim=3, outDim=2，样本数 n
- y1 = sin(x1) + 0.5·x2 + ε
- y2 = 0.4·x1 + 0.6·x3 + ε（ε ~ N(0, noise 滑块)）
- 教学点：y1 非线性、依赖 x1/x2；y2 线性、依赖 x1/x3；x1 被两个输出共享 → 从图与权重可观察「哪个输入影响哪个输出」。

### 多维序列（value=multiseq，仅序列）
- 沿用 sine 任务的多序列切分（nSeq 条、每条 len 步）
- 输入 2 通道：c1 = sin(0.3t + φ)，c2 = cos(0.13t + φ₂)
- 输出 2 通道（同一 t 对齐，逐点式，与 sine 任务一致）：
  - y1_t = sin(0.3(t+1) + φ) —— c1 的下一步，时序依赖，体现 RNN/LSTM 记忆价值
  - y2_t = 0.5·c1_t + 0.5·c2_t —— 瞬时混合，逐点可学
- inDim=2, outDim=2；训练/前向零改动（SeqNet 已多维化）。

## 图表
### 视图选择（自动切换）
- MLP 且 inDim===1 && outDim===1 → 现有散点视图（drawSignal 不动）
- MLP 其他维度（multi、二分类 2→1、多维 CSV）→ 新函数 drawMultiSignal()
- 序列模式 → 扩展现有 drawSeqSignal 支持多通道（保留窗口高亮、滑窗导航；单通道输出与现状一致）

### 多变量视图（drawMultiSignal，MLP 多维）
- 横轴：样本编号 0..N-1；曲线 = 点按序连线 + 小圆点
- 配色按类别分族：输入蓝系、标签绿系、模拟琥珀系（沿用 SIG_COLORS 语义）
- 归一化：每变量独立 min-max；输出变量范围按 标签∪全部预测 计算，防止预测越界出画
- 图内顶部紧凑横排图例（变量名 + 色块，canvas 内绘制）
- 交互复用 SIG 机制：曲线以变量名为 key 注册进 SIG.curves，点击选中/拖动探针/Esc/双击行为不变；sigNearestX 泛化为「当前选中曲线，否则第一条模拟曲线」
- pred-info：无探针时显示选中样本各变量原始值；探针时显示「变量 @样本# 原始值」

### 序列多通道（drawSeqSignal 扩展）
- 输入通道各一条细线（绿系）；标签每输出通道散点；预测每输出通道一条线（琥珀）
- 每通道独立归一化；窗口高亮与 pred-info 保留，pred-info 改为逐输出通道显示 预测/目标

## 涉及文件
- index.html：#data-task 加两个选项（复用 syncDataControls 的 mlp-only/seq-only 禁用逻辑）
- app.js：genData 分支、drawMultiSignal 新增、drawSeqSignal 扩展、sigNearestX 泛化、pred-info 文案
- nn.js / editor.js / style.css：预计零改动

## 测试（smoke harness，先 RED 后 GREEN）
- genData('multi') → inDim=3/outDim=2、行长度正确
- multi 任务下 SIG.curves ≥ 7 条（3 输入 + 2 标签 + 2 模拟）；1→1 任务仍为旧 key（pred/real）
- 二分类任务走新视图
- genData('multiseq') → seq.inDim=2/outDim=2，forwardSeq 输出维度 2
- drawSeqSignal 多通道：raw 曲线数 = 输入通道数、pred 曲线数 = 输出通道数
- 探针信息含原始值；多维 CSV 导入 → 网络维度匹配、新视图生效

## 不做（YAGNI）
- 主画布网络图不改（已支持任意维度）
- 训练/损失不改（已多维就绪）
- 已知 CSV 序列 nSeq=0 问题不在本次范围