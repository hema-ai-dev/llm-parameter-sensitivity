# Historical ranking reanalysis

**English** | [简体中文](README.zh-CN.md)

Saved rankings are re-evaluated without rerunning the model. NDCG uses linear gain from full-universe average ranks and is not directly comparable with the thesis values.

| experiment | spearman | recall@3 | recall@5 | recall@8 | ndcg@3 | ndcg@5 | ndcg@8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exp3A_proxy_gradnorm | 0.659341 | 0.666667 | 1.000000 | 0.750000 | 0.970778 | 0.990219 | 0.909310 |
| exp3A_proxy_linear | 0.642857 | 0.666667 | 0.800000 | 0.875000 | 0.970778 | 0.863024 | 0.928219 |
| exp3E_with_calib_alpha2_calib | 0.412088 | 0.333333 | 0.800000 | 0.750000 | 0.740638 | 0.810428 | 0.853260 |
| exp3E_with_calib | 0.626212 | 0.333333 | 0.800000 | 0.750000 | 0.827395 | 0.928107 | 0.869989 |
| exp3E_with_calib_alpha8_proxy | 0.613481 | 0.666667 | 1.000000 | 0.750000 | 0.951599 | 0.988172 | 0.904561 |
