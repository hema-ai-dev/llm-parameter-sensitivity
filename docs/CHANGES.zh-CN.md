# 整理与修正记录

[English](CHANGES.md) | **简体中文**

本次整理以原 `LLM/scripts/run_sensitivity.py`、`run_sensitivity1.py`、`run_locator.py` 和数据构建脚本的研究逻辑为基础，重组为共享模块与统一命令行。未保留重复的机器路径、服务器提交指令、试验草稿与图表脚本硬编码。

| 原问题 | 整理后的处理 |
| --- | --- |
| embedding编号不一致 | 统一为0；历史−1可识别 |
| 基准／代理／校准的损失和PPL不一致 | 共用有效token的NLL实现 |
| 每个参数组重复反向 | 同一batch共享一次反向 |
| 代理启用dropout | eval模式保留梯度，显式种子 |
| 粗到细没有细粒度输出 | 对所选Block内Attention／FFN重新评分并校准 |
| 指标混用候选集合 | 默认严格校验；子集召回面对完整同类型基准 |
| Spearman任意处理并列 | 平均秩；常数向量返回null |
| 扰动异常后可能残留 | context manager保证恢复 |
| 每次扰动重复加载权重 | 同模型原位扰动与恢复 |
| JS近似支持重复 | 暂时移除该指标，保留PPL／NLL／Top-1 |
| 历史数据与新代码混淆 | historical／reanalysis／runs分别存放 |

新实现会改变实验条件与结果，不宣称逐位复现旧论文。未把原论文文字或结果静默替换为新数值，也未整理参数冻结训练入口。若要验证新实现的实际效果，需要另行提供真实数据证据；重跑整套论文不属于本次整理范围。

本次同步到既有GitHub仓库时，主目录采用整理后的结构。原有脚本、图表和数据保留在提交历史的 [整理前版本](https://github.com/hema-ai-dev/llm-parameter-sensitivity/tree/7ce1bb4a5894b7ff3a545c80e73525cb7132f92b) 中；历史数值的精选导出位于当前版本的 `results/historical`。整套实验重跑不属于本次整理范围，新的实现效果需要独立证据后才能提出新结论。
