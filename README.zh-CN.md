# LLM Parameter Sensitivity

[English](README.md) | **简体中文**

**基于 GPT-2 的参数扰动与梯度代理敏感性分析。** 本项目整理自马赫的本科毕业论文《基于参数扰动的大语言模型敏感性分析研究》，研究不同结构参数受到微小扰动时，语言模型性能和预测行为如何变化，以及能否通过梯度代理与少量扰动校准减少定位成本。

项目包含经过整理的实验实现、历史测量数据、统一口径的历史排序复算，以及离线运行的小型 GPT-2 流程验证。主要研究对象为 GPT-2 Small 和 WikiText-2，结论范围限于已提供的实验。

> **结果状态：** 本仓库整理已有本科毕业成果。历史数据来自原始实验，统一口径复算基于已有排序；代码修正与验证另有记录。历史数据不作为修正后实现的实验验证，现有材料也没有证明校准稳定优于纯代理基线。重跑整套论文实验不属于本次材料整理范围。

[实验方法](docs/METHOD.zh-CN.md) · [历史数据与局限](docs/RESULTS.zh-CN.md) · [验证记录](docs/VALIDATION.zh-CN.md)

## 研究流程

```mermaid
flowchart LR
    A[固定验证子集] --> B[按结构划分参数]
    B --> C[全量显式扰动基准]
    B --> D[共享梯度代理评分]
    D --> E[候选 Block 内 Attention 与 FFN 评分]
    E --> F[少量真实扰动校准]
    F --> G[融合排序]
    C --> H[统一候选集合评价]
    G --> H
```

- 扰动：加性高斯噪声与逐元素缩放噪声，单次只作用于一个参数单元。
- 单元：嵌入层、Transformer Block、Attention、FFN；嵌入层编号统一为 `embedding:0`。
- 测量：有效 token 的平均 NLL、PPL、ΔPPL、ΔNLL 和 Top-1 预测翻转率。
- 定位：梯度范数初筛 → 可选细粒度评分 → 少量扰动校准 → 名次融合。

## 已有结果说明什么

![历史排序复算](docs/figures/historical_comparison.png)

下表来自已有 `final_rank.csv` 的统一复算，使用相同的13个单元和有符号 ΔPPL 均值基准。Spearman 对并列分数使用平均秩，Top-K 并列按单元名称打破。它评估历史排序，不代表修复后模型实验的结果。

| 历史设置 | Spearman | Recall@3 | Recall@5 |
| --- | ---: | ---: | ---: |
| 梯度范数代理 | 0.659 | 0.667 | 1.000 |
| 线性代理 | 0.643 | 0.667 | 0.800 |
| 校准 α=0.2 | 0.412 | 0.333 | 0.800 |
| 校准 α=0.5 | 0.626 | 0.333 | 0.800 |
| 校准 α=0.8 | 0.613 | 0.667 | 1.000 |

校准存在排序质量取舍，不能从这些结果推出普遍优势。完整数值、输入哈希和指标定义见 [复算文件](results/reanalysis/README.zh-CN.md)。

![历史扰动变异](docs/figures/historical_variability.png)

在 ε=1e-4 的历史测量中，多个单元的有符号 ΔPPL 均值小于重复实验的标准差。这里的误差条表示样本标准差，不能理解为置信区间，也不能直接把均值排序称为可靠的参数重要性真值。

## 快速开始

推荐使用独立的 Python 3.11 或3.12环境。下列命令均从仓库根目录执行，适用于 PowerShell 和常见 Unix shell。

### 只查看并复算历史排序

不需要 GPU、PyTorch、模型下载或 WikiText 数据下载。

```sh
python -m pip install -e .
python -m llm_sensitivity.cli analyze-history --out runs/history
python -m unittest discover -s tests -p test_ranking.py -v
```

重新生成展示图需要 `python -m pip install -e ".[plots]"`，然后运行 `python scripts/plot_history.py`。绘图脚本读取已提交的 `results/reanalysis`；先复算到该目录即可同步更新图表数据。

### 验证完整代码路径

安装 CPU 版 PyTorch 后安装实验依赖。CUDA 用户应按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 选择对应构建。

```sh
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[experiments]"
python -m unittest discover -s tests -v
python scripts/smoke_test.py --out runs/smoke
```

Smoke test 使用随机初始化的两层 GPT-2 和人工 token，依次运行全细粒度扰动基准、粗到细代理、校准和全候选召回评价。它不下载模型，不衡量语言理解能力，也不能替代真实数据复现。

### 运行 GPT-2 与 WikiText-2 实验

首次运行需要联网下载模型和数据；权重和缓存不包含在仓库中。

```sh
python -m llm_sensitivity.cli prepare --samples 1000 --max-length 128 --seed 42 --out data/validation.pt
python -m llm_sensitivity.cli baseline --subset data/validation.pt --out runs/baseline --units "embedding,block:all" --runs 5
python -m llm_sensitivity.cli locate --subset data/validation.pt --out runs/proxy --truth runs/baseline/metrics.csv --max-batches 20
python -m llm_sensitivity.cli locate --subset data/validation.pt --out runs/calibrated --truth runs/baseline/metrics.csv --max-batches 20 --calibrate 6 --alpha 0.5
```

细粒度端到端对比需要全细粒度基准，避免只在筛选后的集合内评价召回率：

```sh
python -m llm_sensitivity.cli baseline --subset data/validation.pt --out runs/fine-baseline --units "block_attn:all,block_ffn:all" --runs 5
python -m llm_sensitivity.cli locate --subset data/validation.pt --out runs/fine-calibrated --truth runs/fine-baseline/metrics.csv --max-batches 20 --coarse-to-fine --top-blocks 4 --calibrate 6
```

模型参数可使用 `--model 本地模型目录 --local-files-only`；子集提前生成后，baseline／locate 均可离线运行。`prepare --local-files-only` 只控制 tokenizer，本地数据缓存的离线行为由 datasets 的设置控制。

真实实验可能耗时较长。先使用 `--max-batches 2 --runs 1` 检查流程；不要把此小样本检查作为论文结果。定位阶段和基准阶段的样本预算应完整记录，所有输出目录必须为空以保留每次运行记录。

## 文件结构

```text
src/llm_sensitivity/   参数单元、扰动、梯度代理、排序与统一 CLI
scripts/              GPT-2 离线验证、历史图表生成
tests/                padding、PPL、参数恢复、共享梯度与排序集合检查
results/historical/   原始毕业实验的精选数值文件及来源哈希
results/reanalysis/   统一口径复算，和历史文件分开保存
docs/                 方法、局限、验证与论文项目说明
```

## 实现边界与可选扩展

当前实现保留了按组扰动和梯度范数代理的研究主线，修正了已发现的损失掩码、指标对齐、dropout和细粒度输出问题；详见 [整理记录](docs/CHANGES.zh-CN.md)。当前 CLI 不包含参数冻结训练入口，历史冻结结果仅作为探索材料保留。

如继续开展研究，可以使用统一实现重新比较真实数据结果、增加随机种子和跨样本重复、记录运行成本，或扩展到其他模型与数据集。这些是可选研究方向，不是展示现有本科项目的必要条件。现阶段的结果展示限于已有材料，不声称已验证跨模型泛化或普遍加速。

## 署名与材料范围

论文作者：马赫。项目源自本科毕业研究，原始学校归档材料、学号、评审表、签名、其他同学材料、第三方论文副本和模型权重均未纳入此仓库。论文内容概述见 [项目说明](docs/THESIS.zh-CN.md)。

模型、数据与依赖遵循各自条款。本整理版本没有替作者选择开放源代码许可证；当前授权状态和引用建议见 [RIGHTS.md](RIGHTS.zh-CN.md)。
