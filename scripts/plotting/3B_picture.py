import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def load_metrics(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def safe_get(m: dict, key: str, default=np.nan):
    v = m.get(key, default)
    try:
        return float(v)
    except Exception:
        return default

def main():
    # ====== 修改为你的实际路径 ======
    # small_json = r"/data/home/scvj317/llm_sensitivity/results/exp3B_budget_small/metrics.json"
    # big_json   = r"/data/home/scvj317/llm_sensitivity/results/exp3B_budget_big/metrics.json"
    # out_dir    = r"/data/home/scvj317/llm_sensitivity/results/exp3B_report"
    small_json = r"D:\computer\4\bishe\LLM\results\exp3B_budget_small\metrics.json"
    big_json   = r"D:\computer\4\bishe\LLM\results\exp3B_budget_big\metrics.json"
    out_dir    = r"D:\computer\4\bishe\LLM\results\exp3B_report"
    # ===============================

    os.makedirs(out_dir, exist_ok=True)

    m_small = load_metrics(small_json)
    m_big   = load_metrics(big_json)

    # 预算配置（用于表格与图中标注；与你命令一致）
    budgets = [
        {"budget": "Small", "max_batches": 10, "calib_top_m": 4, "metrics": m_small},
        {"budget": "Big",   "max_batches": 40, "calib_top_m": 8, "metrics": m_big},
    ]

    # -----------------------------
    # Table 3-2: Budget vs Metrics
    # -----------------------------
    # 正文建议放：spearman, recall@5, ndcg@5
    # 同时把 recall@3/@8 与 ndcg@3/@8 也带上（放表里不亏）
    rows = []
    for b in budgets:
        m = b["metrics"]
        rows.append({
            "Budget": b["budget"],
            "max_batches": b["max_batches"],
            "calib_top_m": b["calib_top_m"],
            "spearman": safe_get(m, "spearman"),
            "recall@3": safe_get(m, "recall@3"),
            "recall@5": safe_get(m, "recall@5"),
            "recall@8": safe_get(m, "recall@8"),
            "ndcg@3": safe_get(m, "ndcg@3"),
            "ndcg@5": safe_get(m, "ndcg@5"),
            "ndcg@8": safe_get(m, "ndcg@8"),
            "proxy": m.get("proxy", ""),
            "calibrate": m.get("calibrate", ""),
            "fusion_alpha": safe_get(m, "fusion_alpha"),
        })

    df = pd.DataFrame(rows)
    table_path = os.path.join(out_dir, "table_3_2_exp3B_budget_curve.csv")
    # utf-8-sig 便于 Excel 中文环境打开不乱码
    df.to_csv(table_path, index=False, encoding="utf-8-sig")

    # -----------------------------
    # Fig 3-3: Performance vs Budget
    # -----------------------------
    keys = ["spearman", "recall@5", "ndcg@5"]
    labels = ["Spearman", "Recall@5", "NDCG@5"]

    x = np.arange(len(budgets))
    width = 0.25

    plt.figure()
    for i, key in enumerate(keys):
        vals = [safe_get(b["metrics"], key) for b in budgets]
        plt.bar(x + (i - 1) * width, vals, width=width, label=labels[i])

    plt.xticks(
        x,
        [f'{b["budget"]}\nB={b["max_batches"]}, M={b["calib_top_m"]}' for b in budgets]
    )
    plt.ylim(0, 1.0)
    plt.ylabel("Score")
    plt.xlabel("Budget Setting")
    plt.title("Exp-3B: Performance under Different Budgets")
    plt.legend()
    plt.tight_layout()

    fig1_path = os.path.join(out_dir, "fig_3_3_exp3B_performance_vs_budget.png")
    plt.savefig(fig1_path, dpi=200)
    plt.close()

    # -----------------------------
    # Fig 3-4 (optional / appendix): Radar chart
    # -----------------------------
    radar_keys = ["spearman", "recall@3", "recall@5", "recall@8", "ndcg@5", "ndcg@8"]
    radar_labels = ["Spearman", "R@3", "R@5", "R@8", "NDCG@5", "NDCG@8"]

    angles = np.linspace(0, 2*np.pi, len(radar_keys), endpoint=False).tolist()
    angles += angles[:1]  # close loop

    plt.figure()
    ax = plt.subplot(111, polar=True)

    for b in budgets:
        vals = [safe_get(b["metrics"], k, 0.0) for k in radar_keys]
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=b["budget"])
        ax.fill(angles, vals, alpha=0.08)

    ax.set_thetagrids(np.degrees(angles[:-1]), radar_labels)
    ax.set_ylim(0, 1.0)
    plt.title("Exp-3B: Metric Profile under Different Budgets")
    plt.legend(loc="upper right", bbox_to_anchor=(1.25, 1.10))
    plt.tight_layout()

    fig2_path = os.path.join(out_dir, "fig_3_4_exp3B_radar_optional.png")
    plt.savefig(fig2_path, dpi=200)
    plt.close()

    # -----------------------------
    # Save a merged json summary
    # -----------------------------
    summary = {"small": m_small, "big": m_big}
    summary_path = os.path.join(out_dir, "exp3B_metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("Wrote:")
    print(" -", table_path)
    print(" -", fig1_path)
    print(" -", fig2_path)
    print(" -", summary_path)

if __name__ == "__main__":
    main()
