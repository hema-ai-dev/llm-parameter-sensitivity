import os
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_metrics_json(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_truth(truth_csv: str, epsilon=1e-4, perturb_type="additive", metric="delta_ppl"):
    truth = pd.read_csv(truth_csv)
    truth = truth[(truth["epsilon"] == epsilon) & (truth["perturb_type"] == perturb_type)].copy()
    truth["unit"] = truth["unit_type"].astype(str) + ":" + truth["unit_id"].astype(int).astype(str)
    tv = truth.groupby("unit")[metric].mean().to_dict()
    true_sorted = sorted(tv.keys(), key=lambda u: tv[u], reverse=True)  # high delta_ppl => more sensitive
    return tv, true_sorted

def plot_topk_overlap_heatmap(out_path, truth_top, pred_top):
    mat = np.zeros((len(truth_top), len(pred_top)), dtype=int)
    pred_index = {u:i for i,u in enumerate(pred_top)}
    for r, u in enumerate(truth_top):
        if u in pred_index:
            mat[r, pred_index[u]] = 1

    plt.figure(figsize=(7, 4))
    plt.imshow(mat, aspect="auto")
    plt.yticks(np.arange(len(truth_top)), truth_top, fontsize=8)
    plt.xticks(np.arange(len(pred_top)), pred_top, fontsize=8, rotation=45, ha="right")
    plt.xlabel("Predicted Top-K Units")
    plt.ylabel("Truth Top-K Units")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_proxy_vs_truth_scatter(out_path, df_merge):
    # df_merge columns: unit, proxy_score, truth_score
    plt.figure()
    plt.scatter(df_merge["proxy_score"].values, df_merge["truth_score"].values)
    plt.xlabel("Proxy score (Grad-Norm)")
    plt.ylabel("Truth score (ΔPPL)")
    plt.title("Exp-3C Stage B: Proxy vs Truth (Fine Units)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    # ====== 修改为你的实际路径 ======
    # exp_dir = r"/data/home/scvj317/llm_sensitivity/results/exp3C_stageB_fine_attn_ffn_eval"
    # truth_csv = r"/data/home/scvj317/llm_sensitivity/results/expE_attn_ffn/metrics.csv"
    # out_dir = r"/data/home/scvj317/llm_sensitivity/results/exp3C_report"
    exp_dir = r"D:\computer\4\bishe\LLM\results\exp3C_stageB_fine_attn_ffn_eval"
    truth_csv = r"D:\computer\4\bishe\LLM\results\expE_attn_ffn\metrics.csv"
    out_dir = r"D:\computer\4\bishe\LLM\results\exp3C_report"

    # ===============================

    os.makedirs(out_dir, exist_ok=True)

    # ---------- Table 3-4 ----------
    metrics_path = os.path.join(exp_dir, "metrics.json")
    m = load_metrics_json(metrics_path)

    table = pd.DataFrame([{
        "exp_name": m.get("exp_name", ""),
        "proxy": m.get("proxy", ""),
        "spearman": m.get("spearman", np.nan),
        "recall@3": m.get("recall@3", np.nan),
        "ndcg@3": m.get("ndcg@3", np.nan),
        "recall@5": m.get("recall@5", np.nan),
        "ndcg@5": m.get("ndcg@5", np.nan),
        "recall@8": m.get("recall@8", np.nan),
        "ndcg@8": m.get("ndcg@8", np.nan),
    }])

    table_path = os.path.join(out_dir, "table_3_4_exp3C_stageB_metrics.csv")
    table.to_csv(table_path, index=False, encoding="utf-8-sig")

    # ---------- Load final_rank + truth ----------
    final_rank_path = os.path.join(exp_dir, "final_rank.csv")
    pred = pd.read_csv(final_rank_path)
    pred_sorted = pred.sort_values("final_rank", ascending=True)["unit"].tolist()

    tv, true_sorted = load_truth(truth_csv, epsilon=1e-4, perturb_type="additive", metric="delta_ppl")

    # ---------- Fig 3-6: Top-K overlap heatmap ----------
    K = 8  # fine stage只有8个单元，直接用8最直观
    truth_top = [u for u in true_sorted if u in pred_sorted][:K]
    pred_top = pred_sorted[:K]

    fig1 = os.path.join(out_dir, "fig_3_6_exp3C_topk_overlap_heatmap.png")
    plot_topk_overlap_heatmap(fig1, truth_top, pred_top)

    # ---------- Fig 3-7: Proxy vs Truth scatter (optional) ----------
    # merge proxy_score with truth_score for common units
    pred_common = pred[pred["unit"].isin(tv.keys())].copy()
    pred_common["truth_score"] = pred_common["unit"].map(lambda u: tv.get(u, np.nan))
    pred_common = pred_common.dropna(subset=["truth_score"])

    fig2 = os.path.join(out_dir, "fig_3_7_exp3C_proxy_vs_truth_scatter.png")
    plot_proxy_vs_truth_scatter(fig2, pred_common[["unit","proxy_score","truth_score"]])

    print("Wrote:")
    print(" -", table_path)
    print(" -", fig1)
    print(" -", fig2)

if __name__ == "__main__":
    main()
