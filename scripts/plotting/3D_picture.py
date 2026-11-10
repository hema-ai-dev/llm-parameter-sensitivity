import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_metrics(exp_dir: str) -> dict:
    path = os.path.join(exp_dir, "metrics.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_final_rank(exp_dir: str) -> pd.DataFrame:
    path = os.path.join(exp_dir, "final_rank.csv")
    df = pd.read_csv(path)
    # ensure columns
    if "unit" not in df.columns:
        df["unit"] = df["unit_type"].astype(str) + ":" + df["unit_id"].astype(int).astype(str)
    return df

def plot_metrics_bar(out_path, m1, m2, name1="val1000", name2="val200"):
    # pick a compact set of metrics for the bar chart
    keys = ["spearman", "recall@3", "recall@5", "recall@8", "ndcg@3", "ndcg@5", "ndcg@8"]
    v1 = [float(m1.get(k, np.nan)) for k in keys]
    v2 = [float(m2.get(k, np.nan)) for k in keys]

    x = np.arange(len(keys))
    width = 0.35

    plt.figure(figsize=(10, 4))
    plt.bar(x - width/2, v1, width=width, label=name1)
    plt.bar(x + width/2, v2, width=width, label=name2)
    plt.xticks(x, keys, rotation=30, ha="right")
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.title("Exp-3D: Metrics under Different Data Subsets")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_topk_overlap_heatmap(out_path, top_a, top_b, name_a="val1000", name_b="val200"):
    # overlap matrix rows=top_a, cols=top_b
    mat = np.zeros((len(top_a), len(top_b)), dtype=int)
    idx_b = {u:i for i,u in enumerate(top_b)}
    for r,u in enumerate(top_a):
        if u in idx_b:
            mat[r, idx_b[u]] = 1

    plt.figure(figsize=(7, 4))
    plt.imshow(mat, aspect="auto")
    plt.yticks(np.arange(len(top_a)), top_a, fontsize=8)
    plt.xticks(np.arange(len(top_b)), top_b, fontsize=8, rotation=45, ha="right")
    plt.xlabel(f"Top-K Units ({name_b})")
    plt.ylabel(f"Top-K Units ({name_a})")
    plt.title("Exp-3D: Top-K Overlap across Subsets")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_rank_scatter(out_path, df_a, df_b, name_a="val1000", name_b="val200"):
    # align by unit, compare ranks
    a = df_a[["unit", "final_rank"]].rename(columns={"final_rank": "rank_a"})
    b = df_b[["unit", "final_rank"]].rename(columns={"final_rank": "rank_b"})
    merged = a.merge(b, on="unit", how="inner")
    plt.figure(figsize=(5, 5))
    plt.scatter(merged["rank_a"].values, merged["rank_b"].values)
    plt.xlabel(f"Final rank ({name_a})")
    plt.ylabel(f"Final rank ({name_b})")
    plt.title("Exp-3D: Rank Consistency across Subsets")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def main():
    # ====== 修改为你的实际路径 ======
    # val200_dir = r"/data/home/scvj317/llm_sensitivity/results/exp3D_transfer_val200_test"
    # val1000_dir = r"/data/home/scvj317/llm_sensitivity/results/exp3D_transfer_val1000_ref"  # 你需要跑出来
    # out_dir = r"/data/home/scvj317/llm_sensitivity/results/exp3D_report"
    val200_dir = r"D:\computer\4\bishe\LLM\results\exp3D_transfer_val200_ref"
    val1000_dir = r"D:\computer\4\bishe\LLM\results\exp3D_transfer_val1000_ref"  # 你需要跑出来
    out_dir = r"D:\computer\4\bishe\LLM\results\exp3D_report"
    # ===============================

    os.makedirs(out_dir, exist_ok=True)

    m200 = load_metrics(val200_dir)
    m1000 = load_metrics(val1000_dir)

    # ----- summary table -----
    rows = []
    for name, m in [( "val1000", m1000), ("val200", m200)]:
        rows.append({
            "subset": name,
            "spearman": m.get("spearman", np.nan),
            "recall@3": m.get("recall@3", np.nan),
            "recall@5": m.get("recall@5", np.nan),
            "recall@8": m.get("recall@8", np.nan),
            "ndcg@3": m.get("ndcg@3", np.nan),
            "ndcg@5": m.get("ndcg@5", np.nan),
            "ndcg@8": m.get("ndcg@8", np.nan),
            "proxy": m.get("proxy", ""),
            "max_batches": "20",
            "batch_size": "8",
        })
    table = pd.DataFrame(rows)
    table_path = os.path.join(out_dir, "table_3_5_exp3D_transfer_summary.csv")
    table.to_csv(table_path, index=False, encoding="utf-8-sig")

    # ----- fig 3-8 metrics bar -----
    fig1 = os.path.join(out_dir, "fig_3_8_transfer_metrics_bar.png")
    plot_metrics_bar(fig1, m1000, m200, name1="val1000", name2="val200")

    # ----- fig 3-9 top-k overlap heatmap -----
    df1000 = load_final_rank(val1000_dir)
    df200 = load_final_rank(val200_dir)
    K = 8
    top1000 = df1000.sort_values("final_rank")["unit"].tolist()[:K]
    top200 = df200.sort_values("final_rank")["unit"].tolist()[:K]
    fig2 = os.path.join(out_dir, "fig_3_9_transfer_topk_overlap.png")
    plot_topk_overlap_heatmap(fig2, top1000, top200, name_a="val1000", name_b="val200")

    # ----- fig 3-10 rank scatter (optional) -----
    fig3 = os.path.join(out_dir, "fig_3_10_transfer_rank_scatter.png")
    plot_rank_scatter(fig3, df1000, df200, name_a="val1000", name_b="val200")

    print("Wrote:")
    print(" -", table_path)
    print(" -", fig1)
    print(" -", fig2)
    print(" -", fig3)

if __name__ == "__main__":
    main()
