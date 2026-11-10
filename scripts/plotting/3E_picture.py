import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_metrics(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    # ====== 修改为你的实际路径 ======
    # m_a02 = r"/data/home/scvj317/llm_sensitivity/results/exp3E_with_calib_alpha2_calib/metrics.json"
    # m_a05 = r"/data/home/scvj317/llm_sensitivity/results/exp3E_with_calib/metrics.json"
    # m_a08 = r"/data/home/scvj317/llm_sensitivity/results/exp3E_with_calib_alpha8_proxy/metrics.json"
    # out_dir = r"/data/home/scvj317/llm_sensitivity/results/exp3E_report"
    m_a02 = r"D:\computer\4\bishe\LLM\results\exp3E_with_calib_alpha2_calib\metrics.json"
    m_a05 = r"D:\computer\4\bishe\LLM\results\exp3E_with_calib\metrics.json"
    m_a08 = r"D:\computer\4\bishe\LLM\results\exp3E_with_calib_alpha8_proxy\metrics.json"
    out_dir = r"D:\computer\4\bishe\LLM\results\exp3E_report"

    # ===============================

    os.makedirs(out_dir, exist_ok=True)

    metrics_list = [
        ("0.2", load_metrics(m_a02)),
        ("0.5", load_metrics(m_a05)),
        ("0.8", load_metrics(m_a08)),
    ]

    rows = []
    for alpha, m in metrics_list:
        rows.append({
            "fusion_alpha": float(alpha),
            "spearman": float(m["spearman"]),
            "recall@3": float(m["recall@3"]),
            "recall@5": float(m["recall@5"]),
            "recall@8": float(m["recall@8"]),
            "ndcg@3": float(m["ndcg@3"]),
            "ndcg@5": float(m["ndcg@5"]),
            "ndcg@8": float(m["ndcg@8"]),
        })

    df = pd.DataFrame(rows).sort_values("fusion_alpha")
    table_path = os.path.join(out_dir, "table_3_3_exp3E_alpha_sweep.csv")
    df.to_csv(table_path, index=False, encoding="utf-8-sig")

    # ---- Fig 3-5: alpha vs metrics (line) ----
    x = df["fusion_alpha"].values
    plt.figure()
    plt.plot(x, df["spearman"].values, marker="o", label="Spearman")
    plt.plot(x, df["ndcg@5"].values, marker="o", label="NDCG@5")
    plt.plot(x, df["ndcg@8"].values, marker="o", label="NDCG@8")
    plt.xlabel("Fusion alpha (higher = trust proxy more)")
    plt.ylabel("Score")
    plt.ylim(0, 1.0)
    plt.title("Exp-3E: Effect of Fusion Alpha")
    plt.legend()
    plt.tight_layout()
    fig1 = os.path.join(out_dir, "fig_3_5_alpha_vs_metrics.png")
    plt.savefig(fig1, dpi=200)
    plt.close()

    # ---- Optional: grouped bar (sometimes clearer) ----
    keys = ["spearman", "ndcg@5", "ndcg@8"]
    labels = ["Spearman", "NDCG@5", "NDCG@8"]
    X = np.arange(len(x))
    width = 0.25

    plt.figure()
    for i, k in enumerate(keys):
        plt.bar(X + (i-1)*width, df[k].values, width=width, label=labels[i])
    plt.xticks(X, [str(a) for a in x])
    plt.xlabel("Fusion alpha")
    plt.ylabel("Score")
    plt.ylim(0, 1.0)
    plt.title("Exp-3E: Effect of Fusion Alpha (Bar)")
    plt.legend()
    plt.tight_layout()
    fig2 = os.path.join(out_dir, "fig_3_5_alpha_vs_metrics_bar.png")
    plt.savefig(fig2, dpi=200)
    plt.close()

    print("Wrote:")
    print(" -", table_path)
    print(" -", fig1)
    print(" -", fig2)

if __name__ == "__main__":
    main()
