# 历史毕业实验文件

[English](README.md) | **简体中文**

此目录的数值来自整理前的实验记录，不能视为当前代码重跑结果。原数值保留，机器路径列／字段已移除，文本转为UTF-8。`manifest.json`列出原相对路径、原始与导出SHA-256和转换说明。

- `expA_layer_rank`：嵌入层／Block的显式扰动测量。
- `expB_eps_sweep`：扰动幅度扫描。
- `expE_attn_ffn`：Attention／FFN扰动测量。
- `exp3A`至`exp3E`：代理、预算、细粒度、子集和校准的历史排序与指标。
- `exp4_3`：历史冻结训练汇总，仅供探索记录。

不同实验文件之间有配置和源码版本对应不完整的问题。原指标不一定与当前评价口径相同，详细限制见 [RESULTS.md](../../docs/RESULTS.zh-CN.md)。用于首页的统一复算放在相邻的 `reanalysis` 目录。
