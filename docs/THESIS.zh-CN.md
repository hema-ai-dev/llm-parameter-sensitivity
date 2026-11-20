# 论文与项目说明

[English](THESIS.md) | **简体中文**

论文题目：基于参数扰动的大语言模型敏感性分析研究。

作者：马赫。本项目整理自东北林业大学本科毕业研究，主要实验使用 GPT-2 Small 和 WikiText-2。

研究围绕两个问题：如何通过显式扰动观察不同结构单元对预测行为的影响，以及如何利用梯度代理和有限扰动预算进行候选定位。论文依次讨论模型结构、分层扰动、输出差异与代理校准方案。

本仓库展示经过整理的实验代码与可追溯数值材料，论文归档原件保留在作者本地。原件含学校归档信息，部分图表引用第三方内容；当前没有附上整份论文 PDF，也没有更改论文原件。这里的代码整理、指标修正与历史复算说明是后续整理记录，不改变原论文的历史版本。

## 相关资源

- [GPT-2 模型](https://huggingface.co/openai-community/gpt2)
- [GPT-2 原论文](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [WikiText 数据来源](https://huggingface.co/datasets/Salesforce/wikitext)
- [PyTorch](https://pytorch.org/)
- [Transformers](https://github.com/huggingface/transformers)
- [HAWQ-V2](https://arxiv.org/abs/1911.03852)

## 引用建议

公开使用本项目时，请注明作者、项目名称、[仓库URL](https://github.com/hema-ai-dev/llm-parameter-sensitivity)和所用commit／版本。第三方模型、数据和论文请分别引用原始来源。
