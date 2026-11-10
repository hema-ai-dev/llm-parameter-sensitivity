import os
import math
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Metrics
# -----------------------------
def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman = Pearson(rank(a), rank(b)) without scipy."""
    def rankdata(x):
        temp = np.argsort(x)
        ranks = np.empty_like(temp, dtype=np.float64)
        ranks[temp] = np.arange(len(x), dtype=np.float64)
        return ranks
    ra, rb = rankdata(a), rankdata(b)
    ra = (ra - ra.mean()) / (ra.std() + 1e-12)
    rb = (rb - rb.mean()) / (rb.std() + 1e-12)
    return float((ra * rb).mean())

def dcg_at_k(rels, k):
    rels = rels[:k]
    s = 0.0
    for i, r in enumerate(rels, start=1):
        s += (2.0**r - 1.0) / math.log2(i + 1.0)
    return s

def ndcg_at_k(pred_order, true_rels, k):
    rels = [true_rels.get(u, 0.0) for u in pred_order[:k]]
    ideal = sorted(true_rels.values(), reverse=True)
    denom = dcg_at_k(ideal, k) + 1e-12
    return dcg_at_k(rels, k) / denom

# -----------------------------
# I/O + Normalization
# -----------------------------
def normalize_unit(unit_type: str, unit_id: int) -> str:
    """
    Normalize unit naming across Chapter-2 truth and Chapter-3 prediction.
    Key fix: embedding:-1 -> embedding:0
    """
    if unit_type == "embedding":
        return "embedding:0"
    return f"{unit_type}:{int(unit_id)}"

def load_truth(truth_csv: str, epsilon=1e-4, perturb_type="additive", metric="delta_ppl"):
    truth = pd.read_csv(truth_csv)

    required_cols = {"unit_type", "unit_id", "epsilon", "perturb_type", metric}
    missing = required_cols - set(truth.columns)
    if missing:
        raise ValueError(
            f"[truth_csv] missing columns: {missing}\n"
            f"Found columns: {list(truth.columns)}"
        )

    # filter by perturb config
    truth = truth[(truth["epsilon"] == epsilon) & (truth["perturb_type"] == perturb_type)].copy()

    # normalize unit names (fix embedding:-1 issue)
    truth["unit"] = truth.apply(lambda r: normalize_unit(str(r["unit_type"]), int(r["unit_id"])), axis=1)

    # aggregate truth score by unit
    tv = truth.groupby("unit")[metric].mean().to_dict()

    # true_sorted: higher metric => more sensitive
    true_sorted = sorted(tv.keys(), key=lambda u: tv[u], reverse=True)
    return tv, true_sorted

def load_pred(final_rank_csv: str):
    pred = pd.read_csv(final_rank_csv)

    # accept either 'unit' or ('unit_type','unit_id')
    if "unit" not in pred.columns:
        if {"unit_type", "unit_id"}.issubset(set(pred.columns)):
            pred["unit"] = pred.apply(lambda r: normalize_unit(str(r["unit_type"]), int(r["unit_id"])), axis=1)
        else:
            raise ValueError("[final_rank.csv] must contain 'unit' or ('unit_type','unit_id').")

    if "final_rank" not in pred.columns:
        raise ValueError("[final_rank.csv] missing column: final_rank")

    pred_sorted = pred.sort_values("final_rank", ascending=True)["unit"].tolist()
    pred_score = {u: -i for i, u in enumerate(pred_sorted)}  # for Spearman
    return pred_sorted, pred_score

# -----------------------------
# Evaluation
# -----------------------------
def eval_method(tv, true_sorted, pred_sorted, pred_score, k_list=(3, 5, 8)):
    # align units
    common = [u for u in pred_sorted if u in tv]
    if len(common) < 5:
        raise ValueError(f"Too few common units between truth and prediction: {len(common)}")

    pred_scores = np.array([pred_score[u] for u in common], dtype=np.float64)
    true_scores = np.array([tv[u] for u in common], dtype=np.float64)

    metrics = {}
    metrics["spearman"] = spearman_corr(pred_scores, true_scores)

    # for NDCG: rank-based, non-negative relevance (stable & top-K oriented)
    for k in k_list:
        true_top = set(true_sorted[:k])
        pred_top = set(pred_sorted[:k])
        metrics[f"recall@{k}"] = float(len(true_top & pred_top) / max(1, len(true_top)))

        # relevance mapping: top-1 rel=k, top-2 rel=k-1, ..., top-k rel=1
        rels = {u: float(k - i) for i, u in enumerate(true_sorted[:k])}
        metrics[f"ndcg@{k}"] = float(ndcg_at_k(pred_sorted, rels, k))

    return metrics

# -----------------------------
# Plotting
# -----------------------------
def plot_recall_at_k(out_path, rows, k_list=(3, 5, 8)):
    ks = list(k_list)
    x = np.arange(len(ks))
    width = 0.35

    plt.figure()
    for i, r in enumerate(rows):
        y = [r[f"recall@{k}"] for k in ks]
        plt.bar(x + (i - (len(rows)-1)/2) * width, y, width=width, label=r["method"])
    plt.xticks(x, [str(k) for k in ks])
    plt.xlabel("K")
    plt.ylabel("Recall@K")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_topk_overlap(out_path, truth_top, pred_top, title=None):
    mat = np.zeros((len(truth_top), len(pred_top)), dtype=int)
    pred_index = {u: i for i, u in enumerate(pred_top)}
    for r, u in enumerate(truth_top):
        if u in pred_index:
            mat[r, pred_index[u]] = 1

    plt.figure(figsize=(7, 4.5))
    plt.imshow(mat, aspect="auto")
    plt.yticks(np.arange(len(truth_top)), truth_top, fontsize=9)
    plt.xticks(np.arange(len(pred_top)), pred_top, fontsize=9, rotation=45, ha="right")
    plt.xlabel("Predicted Top-K Units")
    plt.ylabel("Truth Top-K Units")
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

# -----------------------------
# Main
# -----------------------------
def main():
    # ====== 修改为你的本地路径 ======
    truth_csv = r"D:\computer\4\bishe\LLM\results\expA_layer_rank\metrics.csv"
    grad_final = r"D:\computer\4\bishe\LLM\results\exp3A_proxy_gradnorm\final_rank.csv"
    linear_final = r"D:\computer\4\bishe\LLM\results\exp3A_proxy_linear\final_rank.csv"
    out_dir = r"D:\computer\4\bishe\LLM\results\exp3A_report"
    # ===============================

    os.makedirs(out_dir, exist_ok=True)

    k_list = (3, 5, 8)
    tv, true_sorted = load_truth(truth_csv, epsilon=1e-4, perturb_type="additive", metric="delta_ppl")

    # Grad-Norm
    pred_sorted_g, pred_score_g = load_pred(grad_final)
    m_g = eval_method(tv, true_sorted, pred_sorted_g, pred_score_g, k_list=k_list)
    m_g["method"] = "Proxy-only (Grad-Norm)"

    # Linear
    pred_sorted_l, pred_score_l = load_pred(linear_final)
    m_l = eval_method(tv, true_sorted, pred_sorted_l, pred_score_l, k_list=k_list)
    m_l["method"] = "Proxy-only (Linear Approx.)"

    # Table 3-1
    table = pd.DataFrame([m_g, m_l])[["method", "spearman",
                                     "recall@3", "recall@5", "recall@8",
                                     "ndcg@3", "ndcg@5", "ndcg@8"]]
    table_path = os.path.join(out_dir, "table_3_1_exp3A.csv")
    table.to_csv(table_path, index=False, encoding="utf-8-sig")

    # Fig 3-1 Recall@K
    fig1_path = os.path.join(out_dir, "fig_3_1_recall_at_k.png")
    plot_recall_at_k(fig1_path, [m_g, m_l], k_list=k_list)

    # Fig 3-2 Top-K overlap (建议画两张：Grad 与 Linear 各一张)
    K = 8
    truth_top = true_sorted[:K]

    fig2_g = os.path.join(out_dir, "fig_3_2_topk_overlap_gradnorm.png")
    plot_topk_overlap(fig2_g, truth_top, pred_sorted_g[:K], title="Top-K Overlap (Grad-Norm)")

    fig2_l = os.path.join(out_dir, "fig_3_2_topk_overlap_linear.png")
    plot_topk_overlap(fig2_l, truth_top, pred_sorted_l[:K], title="Top-K Overlap (Linear Approx.)")

    # Save summary json
    summary_path = os.path.join(out_dir, "exp3A_metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"grad_norm": m_g, "linear": m_l}, f, indent=2, ensure_ascii=False)

    print("Wrote:")
    print(" -", table_path)
    print(" -", fig1_path)
    print(" -", fig2_g)
    print(" -", fig2_l)
    print(" -", summary_path)

if __name__ == "__main__":
    main()
