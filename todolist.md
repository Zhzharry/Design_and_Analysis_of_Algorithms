这是为你专门精简并深度扩写后的 **「大作业通关 To-Do List」**。

这里去除了论文和 PPT 的琐碎行政任务，**只保留阶段一和阶段二**，并将阶段二的算法原理、数学表达、PyTorch 底层实现机制以及具体实验步骤进行了无死角的白话文扩写。你可以直接根据这个清单里的技术细节来写你的代码和实验设计。

---

# 📌 剪枝大作业技术通关 To-Do List（核心实验版）

## 🏷️ 调研算法全称

| 项目 | 内容 |
|------|------|
| **英文学术全称** | $L_1$-norm Unstructured Magnitude Pruning |
| **中文标准全称** | 基于 $L_1$ 范数的非结构化幅度剪枝 |
| **通俗说法** | 权重剪枝 / 连接剪枝（按权重绝对值大小淘汰，不按通道整块删除） |
| **对应 PyTorch API** | `torch.nn.utils.prune.l1_unstructured`（单层）或 `global_unstructured`（全模型统一阈值） |

> **与「结构化剪枝」的区别（写报告时可一句话带过）：** 非结构化剪枝是矩阵内零散置零；结构化剪枝会整通道/整滤波器删除，硬件加速更明显，但本实验采用前者即可满足课程要求。

---

## 🟥 阶段一：环境准备与 Baseline 模型建立

> **目标：** 搭建**不含剪枝**的 MNIST 分类基准，得到可复现的高准确率 checkpoint，作为阶段二每次实验的统一起点。

### 推荐固定超参（控制变量，后续不要改）

| 配置项 | 建议值 | 说明 |
|--------|--------|------|
| 随机种子 | `42`（train / val / test 划分与初始化均固定） | 保证多次运行 baseline 一致 |
| 设备 | `cuda` 若可用，否则 `cpu` | 记录实际使用的设备 |
| Batch size | `64` 或 `128` | 与剪枝后微调保持一致 |
| 优化器 | `Adam(lr=1e-3)` 或 `SGD(lr=0.01, momentum=0.9)` | 二选一，全文统一 |
| 损失函数 | `CrossEntropyLoss` | 多分类标准配置 |
| Baseline 训练轮数 | `5` epoch（可 3~5，以测试集稳定 >98% 为准） | 时间紧可 3 epoch，但需写明 |
| 数据预处理 | `ToTensor()` + 归一化 `mean=0.1307, std=0.3081` | MNIST 官方常用归一化 |

- [ ] **1.1 准备轻量化仿真环境**
  - 安装 Python 3.8+、PyTorch、torchvision、matplotlib、jupyter（可选）。
  - 建议本地 Jupyter 分块调试；最终实验脚本可整理为 `train_baseline.py` / `prune_experiment.py` 便于复现。
  - 在代码开头打印 `torch.__version__`，写入实验记录（环境版本影响极小但体现规范性）。

- [ ] **1.2 加载 MNIST 数据集**
  - 使用 `torchvision.datasets.MNIST`，`train=True` 共 60,000 张，`train=False` 测试集 10,000 张。
  - 图像规格：单通道灰度，$28 \times 28$。
  - `DataLoader` 设置 `shuffle=True`（仅训练集），`num_workers=0`（Windows 下可先设 0 避免多进程报错）。

- [ ] **1.3 构建 CNN 基准网络（LeNet 风格简化版）**

  本清单采用**两层卷积 + 两层全连接**的轻量结构（非完整 LeNet-5 的三层 FC，但足够完成剪枝实验）：

  | 层 | 配置 | 输出特征图尺寸（输入 $1\times28\times28$） |
  |----|------|---------------------------------------------|
  | conv1 | `Conv2d(1→16, kernel=5, padding=0)` | $16\times24\times24$ |
  | pool | `MaxPool2d(2)` | $16\times12\times12$ |
  | conv2 | `Conv2d(16→32, kernel=5, padding=0)` | $32\times8\times8$ |
  | pool | `MaxPool2d(2)` | $32\times4\times4$ |
  | fc1 | 展平后 `Linear(512, 120)` | — |
  | fc2 | `Linear(120, 10)` | 10 类 logits |

  - 激活：卷积/全连接后接 `ReLU`（最后一层 fc 前不接 ReLU，直接 logits）。
  - **参数量统计：** 编写函数统计 `sum(p.numel() for p in model.parameters())`，baseline 约 **4.2万** 量级（具体以你代码打印为准）。

- [ ] **1.4 训练并保存 Baseline**
  - 训练至测试集准确率 **≥ 98%**（常见约 98.5%~99%，低于 98% 先调 epoch / lr，再进入阶段二）。
  - **必须记录并保存：**
    - 测试集准确率 `baseline_acc`
    - 总参数量 `baseline_params`
    - 完整 `state_dict` → `baseline_model.pth`
  - 可选：保存 `loss/acc` 随 epoch 曲线图 `baseline_training_curve.png`，报告里可作附录。

---

## 🟨 阶段二：算法深度实现与控制变量仿真实验

> **目标：** 用代码复现 $L_1$ 非结构化幅度剪枝，完成**多组剪枝比例 ×（剪枝直测 vs 微调恢复）** 的对比实验，并产出可视化图表与数据表。

### 📝 技术深度解构：算法在做什么？

该算法本质是 **「按幅度末位淘汰」**，包含三个核心逻辑：

1. **重要性度量（$L_1$ / 幅度）**  
   对每个权重 $w$，用 $|w|$ 衡量「贡献强弱」。$|w|$ 越大越重要；越接近 0 越可删。$L_1$ 剪枝名中的 $L_1$ 即强调按**绝对值**而非平方（$L_2$）排序。

2. **非结构化（Unstructured）**  
   在**单个参数张量**内部按元素排序，最小的若干比例置零，**不**按输出通道整组删除。剪枝后零元素**分散**在矩阵各处，稀疏模式不规则，压缩后仍要专用稀疏算子才能加速（课程报告可写一句即可）。

3. **PyTorch 掩码机制（Mask）**  
   - 调用 `prune.l1_unstructured` 后，该层会注册 `weight_orig`（原权重）与 `weight_mask`（0/1 掩码）等**缓冲区**。
   - 前向时有效权重为：`weight = weight_orig * weight_mask`（被 mask 为 0 的位置不参与有效连接）。
   - **注意：** 张量**形状不变**（仍是原 `out×in×k×k`），只是数值稀疏；这与「结构化剪枝缩小矩阵」不同。

4. **实验设计建议（先定策略再写代码）**  
   - **方案 A（推荐，报告好写）：** 对 `conv1、conv2、fc1、fc2` 的 `weight` **分别**施加**相同** `amount`，即每层都剪去该层权重的 $p\%$。  
   - **方案 B（更贴近「全局冗余」）：** 收集所有待剪枝层的 `weight`，用 `prune.global_unstructured` 按**全模型统一阈值**剪 $p\%$（总稀疏度更精确）。  
   - 本清单后续步骤默认 **方案 A**；若用方案 B，需在报告中说明与 A 的差异。

---

### 💻 核心代码级 To-Do 指南

- [ ] **2.1 引入 PyTorch 官方剪枝库**

  ```python
  import torch.nn.utils.prune as prune
  ```

- [ ] **2.2 编写「可复用」的单次剪枝函数**

  - 输入：模型 `model`、剪枝比例 `amount`（0~1，如 `0.3` 表示剪掉该层 **30%** 最小幅度权重）、待剪枝层列表。
  - 对每一层执行（示例）：

    ```python
    prune_targets = [
        (model.conv1, "weight"),
        (model.conv2, "weight"),
        (model.fc1, "weight"),
        (model.fc2, "weight"),
    ]
    for module, name in prune_targets:
        prune.l1_unstructured(module, name=name, amount=amount)
    ```

  - **不要**只对 `conv2` 单层剪枝就跑全套对比实验（除非单独做「消融：哪层更敏感」）；主实验应对**所有卷积/全连接 weight** 一致处理。

- [ ] **2.3 编写稀疏度（Zero Rate）统计函数**

  - 剪枝后应用 `weight` 已是掩码乘积，统计零元素可用：

    ```python
    def layer_sparsity(module):
        w = module.weight.detach()
        zeros = (w == 0).sum().item()
        total = w.numel()
        return 100.0 * zeros / total, zeros, total
    ```

  - 汇总**全模型稀疏度**（报告必填）：

    ```python
    def global_sparsity(model):
        zeros = total = 0
        for m in [model.conv1, model.conv2, model.fc1, model.fc2]:
            z, t = (m.weight == 0).sum().item(), m.weight.numel()
            zeros += z
            total += t
        return 100.0 * zeros / total
    ```

  - 打印每层 + 全局稀疏度，与设定的 `amount` 对照（应大致接近，浮点边界可能有微小偏差）。

- [ ] **2.4 编写评估函数（剪枝后直测）**

  - `model.eval()` + `torch.no_grad()`，在**完整 10,000 张测试集**上算准确率。
  - 剪枝后**立即**评估一次，得到「未微调准确率」`acc_after_prune`。
  - 同时记录推理耗时（可选）：`time.perf_counter()` 包一层 forward，体现稀疏未加速时耗时可能变化不大（可写进报告讨论）。

- [ ] **2.5 编写微调（Fine-tune）挽救逻辑**

  - 剪枝后准确率下降是正常现象；用**小学习率**短训恢复。
  - **推荐超参：** `Adam(lr=1e-4)` 或 baseline 学习率的 **1/10**，微调 **1~3 epoch**（主实验可统一 1 epoch，90% 剪枝可额外试 3 epoch 作补充）。
  - **关键：** 在仍保留 `prune` 封装的模块上训练时，PyTorch 会通过 hook **把已剪枝位置的梯度置零**，掩码位置不会被更新，无需手写「每步乘 mask」。
  - 微调结束后再测 `acc_after_finetune`。
  - **可选（导出部署权重）：** `prune.remove(module, 'weight')` 将掩码合并进普通 `Parameter`，得到永久稀疏权重（实验循环中若每次从 baseline 重新加载，则**不必** remove，避免状态混乱）。

- [ ] **2.6 实验主循环：控制变量 5 组剪枝比例**

  对 `amount ∈ {0.1, 0.3, 0.5, 0.7, 0.9}` **各跑一轮完整流程**：

  ```text
  加载 baseline_model.pth（重置模型 + 加载权重）
    → 施加剪枝 amount
    → 统计稀疏度
    → 测试 acc_after_prune
    → 微调 1 epoch
    → 测试 acc_after_finetune
    → 将一行结果写入 results 表 / CSV
  ```

  - **严禁**在上一轮剪枝残缺的模型上继续叠剪（除非专门做「迭代剪枝」拓展实验）。
  - 每组实验使用**相同**随机种子与 DataLoader 配置。

- [ ] **2.7 数据采集与记录表（仿真实验 20% 的硬性产出）**

  建议维护如下表格（可复制到 Excel / 论文附录）：

  | 剪枝比例 amount | 全局稀疏度(%) | 参数量(不变) | 剪枝后准确率(%) | 微调后准确率(%) | 相对 baseline 下降(%) |
  |-----------------|---------------|--------------|-----------------|-----------------|------------------------|
  | 0.1 | | | | | |
  | 0.3 | | | | | |
  | 0.5 | | | | | |
  | 0.7 | | | | | |
  | 0.9 | | | | | |

  - **相对下降** = `baseline_acc - acc_after_finetune`（或分别记录 prune / finetune 两列）。
  - 另附一句文字结论：例如「50% 稀疏度下微调可恢复至 baseline 的 xx% 以内」。

- [ ] **2.8 绘制可视化图表**

  - 图 1（必做）：`pruning_vs_accuracy.png`
    - **X 轴：** 剪枝比例 10% ~ 90%
    - **Y 轴：** 测试准确率 (%)
    - **曲线 1：** 剪枝后未微调
    - **曲线 2：** 剪枝 + 微调后
    - 水平虚线：baseline 准确率
  - 图 2（建议）：`sparsity_vs_accuracy.png`（X 轴用实测全局稀疏度，比 amount 更严谨）
  - 图 3（可选）：某层 `conv2.weight` 剪枝前后热力图，直观展示「零散置零」

---

### 📊 预期现象与表述注意（避免报告被扣分）

| 剪枝比例 | 剪枝后（未微调） | 微调后 | 报告应如何解释 |
|----------|------------------|--------|----------------|
| 10%~30% | 小幅下降 | 多数可接近 baseline | 冗余参数较多，轻剪几乎无损 |
| 50% | 明显下降 | 通常可恢复到 ~95%+ | 体现「过参数化」与微调必要性 |
| 70% | 可能骤降 | 明显恢复但仍可能有 1~3% 差距 | 强稀疏下依赖微调重分配表示 |
| 90% | 常接近随机猜测（~10%） | **不一定**能回到 95%+ | 不要写死「90% 仍能 98%」；若恢复不佳，如实写并分析原因 |

> **原则：** 实验结果以你跑出的数据为准；上表是**常见趋势**，不是承诺数值。若 90% 微调后仍很差，可改为讨论「极限稀疏下模型容量不足」。

---

### 🔍 阶段二自检清单（交作业前勾选）

- [ ] 每组实验均从**同一** `baseline_model.pth` 重启
- [ ] 剪枝作用于**所有** conv / fc 的 `weight`（或全文说明为何只用 global）
- [ ] 记录了 baseline 准确率、参数量、五组 prune / finetune 准确率
- [ ] 有折线图 + 数据表，图中坐标轴有标签与图例
- [ ] 报告中解释了 $L_1$、非结构化、Mask 三个概念，并配有稀疏度统计截图

---

### 📎 可选拓展（有余力再做，非必交）

- [ ] 对比「只剪 fc」vs「只剪 conv」的敏感度
- [ ] 剪枝后统计模型文件大小（`state_dict` 存盘体积不变，需额外稀疏存储格式才能变小——可作讨论点）
- [ ] 使用 `torch.nn.utils.prune.is_pruned(module)` 检查剪枝状态，防止重复剪枝报错

---

## 文件与产出物建议命名

| 文件 | 用途 |
|------|------|
| `baseline_model.pth` | 阶段一训练产物 |
| `results_pruning.csv` | 五组实验数值 |
| `pruning_vs_accuracy.png` | 主对比图 |
| `experiment_report.md` / 课程要求 doc | 文字 + 截图整合 |

完成以上清单即可覆盖「算法实现 + 控制变量仿真 + 可视化」三条主线；论文与 PPT 可在此数据基础上另行组织。
