# 验证记录

[English](VALIDATION.md) | **简体中文**

初始本地验证日期：2026年11月19日。远端CI状态核对日期：2026年11月20日。

本记录只描述实际执行的验证。初始本地整理时没有运行完整的 GPT-2 Small／WikiText-2 论文实验，远端CI的后续状态另列于下文。

本次交付是已有成果整理。下面列出的未执行实验说明验证边界，不代表整理任务尚未完成，也不构成要求作者重跑整套论文的前提。

## 历史材料与评价

- 51个导出历史 CSV／JSON 均记录原始与导出哈希，移除机器路径并保留数值。
- 五组历史排序已通过统一13单元、并列平均秩口径复算，结果位于 `results/reanalysis`。
- 历史结果展示图由 `scripts/plot_history.py` 生成，未使用无法追溯的人工绘图数据。
- 排序模块的6个测试已通过：ID别名、并列、常数向量、集合不匹配、部分集合召回和融合。

## 模型代码验证

13项测试已全部通过：6项排序测试、7项模型数值与流程测试。模型测试覆盖padding标签、不同batch划分的PPL一致性、扰动异常恢复、共享反向传播、关闭dropout后的确定性、零扰动和细粒度校准输出。

`scripts/smoke_test.py` 已在CPU运行通过，使用 Transformers 的真实两层GPT-2结构、随机权重与人工token，依次执行全细粒度扰动基准、候选Block选择、Attention／FFN重新评分、校准与完整候选召回评价。随机权重／人工 token 仅验证执行和数值约束，不能证明真实任务效果。

初始本地执行环境：Windows，Python 3.14.7，PyTorch 2.15.0+cpu，Transformers 4.57.2。PyTorch wheel从官方索引下载并核对SHA-256。README建议的Python 3.11／3.12未在该次本地环境验证；后续Python 3.12远端检查见下文。

项目已成功构建wheel并安装到独立目录；安装后的历史复算与仓库提交的comparison.csv完全一致。还使用保存到本地的微型GPT-2模型与人工子集，验证了baseline／locate两个命令行入口，确认细粒度基准含4个单元、候选含2个单元、覆盖率为0.5，运行配置与评价JSON均成功写出。

完整WikiText数据准备、预训练GPT-2真实数据实验、CUDA性能与显存测量尚未执行。

## 远端CI

整理提交 `c67b17d60edca1c479dc27369524470dae8fb60b` 已通过仓库GitHub Actions检查，工作流配置为Ubuntu和Python 3.12：[成功运行记录](https://github.com/hema-ai-dev/llm-parameter-sensitivity/actions/runs/44653531739)。这与初始Windows本地验证是不同的检查；后续提交各有独立的运行状态。

## 材料检查

对导出仓库检查了机器绝对路径、原材料中的学生编号、常见访问令牌和私钥标记，以及 Markdown 本地链接。检查只针对导出文件，未声称审查整个原始毕业目录或所有潜在隐私形式。
