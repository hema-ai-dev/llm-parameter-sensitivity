import os
import glob
import math
import warnings
from typing import Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# 0) 你需要改的地方
# -----------------------------
EXP_A_CSV_GLOB = r"D:\computer\4\bishe\LLM\results\expA_layer_rank\metrics.csv"   # 例如: "logs/expA*.csv" 或 "/path/to/expA_layer_rank*.csv"
OUT_DIR = "figs/expA"
EPS_TARGET = 1e-4

# -----------------------------
# 1) 画图全局样式（论文友好）
# -----------------------------
def set_pub_style():
    plt.rcParams.update({
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "legend.fontsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

# -----------------------------
# 2) 数据读取与标准化
# -----------------------------
def read_expA_csvs(csv_glob: str) -> pd.DataFrame:
    paths = sorted(glob.glob(csv_glob))
    if not paths:
        raise FileNotFoundError(
            f"未找到任何CSV：{csv_glob}\n"
            f"请检查 EXP_A_CSV_GLOB 路径/通配符是否正确。"
        )
    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        df["__source_file"] = os.path.basename(p)
        dfs.append(df)
    data = pd.concat(dfs, ignore_index=True)

    # 基本字段检查（你可以按你真实列名做微调）
    required_cols = ["epsilon", "perturb_type", "unit_type", "unit_id", "delta_ppl", "top1_flip_rate"]
    miss = [c for c in required_cols if c not in data.columns]
    if miss:
        raise KeyError(f"CSV 缺少必要列：{miss}\n现有列：{list(data.columns)}")

    # 类型修正
    data["epsilon"] = pd.to_numeric(data["epsilon"], errors="coerce")
    data["unit_id"] = pd.to_numeric(data["unit_id"], errors="coerce")
    data["delta_ppl"] = pd.to_numeric(data["delta_ppl"], errors="coerce")
    data["top1_flip_rate"] = pd.to_numeric(data["top1_flip_rate"], errors="coerce")
    data["perturb_type"] = data["perturb_type"].astype(str)
    data["unit_type"] = data["unit_type"].astype(str)

    # 去掉无效行
    data = data.dropna(subset=["epsilon", "perturb_type", "unit_type", "unit_id", "delta_ppl", "top1_flip_rate"])
    data["unit_id"] = data["unit_id"].astype(int)

    return data

def filter_eps(df: pd.DataFrame, eps_target: float) -> pd.DataFrame:
    # 处理浮点误差：用 isclose
    m = np.isclose(df["epsilon"].values, eps_target, rtol=0, atol=1e-12)
    out = df.loc[m].copy()
    if out.empty:
        # 给一个可读的提示：有哪些 epsilon
        eps_list = sorted(df["epsilon"].unique().tolist())
        raise ValueError(f"筛选 epsilon={eps_target} 后数据为空。可用 epsilon：{eps_list}")
    return out

# -----------------------------
# 3) 单元排序与标签（Embedding + Block1–12）
# -----------------------------
def unit_sort_key(unit_type: str, unit_id: int) -> Tuple[int, int]:
    """
    将 embedding 放在最前，其次 block 0..11
    其它 unit_type 放在最后（如果存在）
    """
    ut = unit_type.lower()
    if "embed" in ut:
        return (0, 0)
    if "block" in ut:
        return (1, unit_id)
    return (2, unit_id)

def make_unit_label(unit_type: str, unit_id: int) -> str:
    ut = unit_type.lower()
    if "embed" in ut:
        return "Embedding"
    if "block" in ut:
        # 你的要求：Block1–12（而 unit_id 通常是 0–11）
        return f"Block{unit_id+1}"
    return f"{unit_type}:{unit_id}"

def add_unit_label_and_order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["unit_label"] = [make_unit_label(t, i) for t, i in zip(df["unit_type"], df["unit_id"])]
    df["__sort"] = [unit_sort_key(t, i) for t, i in zip(df["unit_type"], df["unit_id"])]
    return df

# -----------------------------
# 4) 统计聚合：mean ± std
# -----------------------------
def agg_mean_std(df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    g = df.groupby(["unit_type", "unit_id"], as_index=False)[value_col].agg(["mean", "std", "count"])
    g.columns = ["unit_type", "unit_id", "mean", "std", "count"]
    g = add_unit_label_and_order(g)
    g = g.sort_values("__sort").drop(columns="__sort")
    return g

# -----------------------------
# 5) 保存工具
# -----------------------------
def save_fig(fig, out_dir: str, stem: str):
    ensure_dir(out_dir)
    png = os.path.join(out_dir, f"{stem}.png")
    pdf = os.path.join(out_dir, f"{stem}.pdf")
    fig.tight_layout()
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    print(f"[OK] Saved: {png}")
    print(f"[OK] Saved: {pdf}")

# -----------------------------
# 6) Figure 1: ΔPPL 层级敏感性排序（additive / scaling 分开画）
# -----------------------------
def plot_bar_mean_std(g: pd.DataFrame, title: str, y_label: str):
    x = np.arange(len(g))
    y = g["mean"].values
    yerr = g["std"].values

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    ax.bar(x, y, yerr=yerr, capsize=3, linewidth=0)
    ax.set_title(title)
    ax.set_ylabel(y_label)
    ax.set_xticks(x)
    ax.set_xticklabels(g["unit_label"].tolist(), rotation=35, ha="right")
    ax.margins(x=0.01)
    return fig, ax

def fig1_delta_ppl_bars(df_eps: pd.DataFrame, out_dir: str):
    for pt in ["additive", "scaling"]:
        sub = df_eps[df_eps["perturb_type"] == pt].copy()
        if sub.empty:
            warnings.warn(f"Figure1: perturb_type={pt} 数据为空，跳过。")
            continue
        g = agg_mean_std(sub, "delta_ppl")
        fig, ax = plot_bar_mean_std(
            g,
            title=f"Layer-wise Sensitivity Ranking (ΔPPL) — perturb_type={pt}, epsilon={EPS_TARGET:g}",
            y_label="mean(ΔPPL) ± std"
        )
        save_fig(fig, out_dir, f"fig1_delta_ppl_bar_{pt}_eps{EPS_TARGET:g}")
        plt.close(fig)

# -----------------------------
# 7) Figure 2: Top-1 flip 层级敏感性排序（additive / scaling 分开画）
# -----------------------------
def fig2_top1_flip_bars(df_eps: pd.DataFrame, out_dir: str):
    for pt in ["additive", "scaling"]:
        sub = df_eps[df_eps["perturb_type"] == pt].copy()
        if sub.empty:
            warnings.warn(f"Figure2: perturb_type={pt} 数据为空，跳过。")
            continue
        g = agg_mean_std(sub, "top1_flip_rate")
        fig, ax = plot_bar_mean_std(
            g,
            title=f"Layer-wise Sensitivity Ranking (Top-1 Flip) — perturb_type={pt}, epsilon={EPS_TARGET:g}",
            y_label="mean(Top-1 flip rate) ± std"
        )
        save_fig(fig, out_dir, f"fig2_top1_flip_bar_{pt}_eps{EPS_TARGET:g}")
        plt.close(fig)

# -----------------------------
# 8) Spearman 相关（可选）
#    不依赖 scipy：用 pandas rank 做 Spearman
# -----------------------------
def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    xr = pd.Series(x).rank(method="average").to_numpy()
    yr = pd.Series(y).rank(method="average").to_numpy()
    # Pearson on ranks
    if np.std(xr) < 1e-12 or np.std(yr) < 1e-12:
        return float("nan")
    return float(np.corrcoef(xr, yr)[0, 1])

# -----------------------------
# 9) Figure 3: 扰动形式一致性（实验C）散点图
#    每层：x=additive mean(ΔPPL), y=scaling mean(ΔPPL)
# -----------------------------
def fig3_additive_vs_scaling_scatter(df_eps: pd.DataFrame, out_dir: str):
    # 聚合到每层均值
    sub = df_eps[df_eps["perturb_type"].isin(["additive", "scaling"])].copy()
    if sub.empty:
        raise ValueError("Figure3: additive/scaling 数据为空。")

    g = sub.groupby(["perturb_type", "unit_type", "unit_id"], as_index=False)["delta_ppl"].mean()
    g = add_unit_label_and_order(g)

    pivot = g.pivot_table(
        index=["unit_type", "unit_id", "unit_label"],
        columns="perturb_type",
        values="delta_ppl",
        aggfunc="mean"
    ).reset_index()

    if "additive" not in pivot.columns or "scaling" not in pivot.columns:
        raise ValueError("Figure3: pivot 后缺少 additive 或 scaling 列。")

    x = pivot["additive"].to_numpy()
    y = pivot["scaling"].to_numpy()

    rho = spearman_corr(x, y)

    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.scatter(x, y)

    # 标注点（只标注 Block/Embedding，便于论文阅读）
    for _, r in pivot.iterrows():
        ax.annotate(
            r["unit_label"],
            (r["additive"], r["scaling"]),
            textcoords="offset points",
            xytext=(4, 3),
            ha="left",
            fontsize=9
        )

    ax.set_title(f"Perturbation-Form Consistency (ΔPPL) — epsilon={EPS_TARGET:g}\nSpearman ρ = {rho:.3f}")
    ax.set_xlabel("additive: mean(ΔPPL)")
    ax.set_ylabel("scaling: mean(ΔPPL)")
    ax.grid(True)

    # 参考对角线 y=x（帮助直观看一致性）
    xy_min = float(np.nanmin([x.min(), y.min()]))
    xy_max = float(np.nanmax([x.max(), y.max()]))
    ax.plot([xy_min, xy_max], [xy_min, xy_max], linewidth=1)

    save_fig(fig, out_dir, f"fig3_additive_vs_scaling_scatter_eps{EPS_TARGET:g}")
    plt.close(fig)

# -----------------------------
# 10) Figure 4: 全局 vs 局部指标一致性（实验D）散点图
#     每层：x=mean(delta_ppl), y=mean(top1_flip_rate)
#     说明：这里默认“跨 perturb_type 聚合”，并额外提供按 perturb_type 着色版本（更信息密度）
# -----------------------------
def fig4_global_vs_local_scatter(df_eps: pd.DataFrame, out_dir: str):
    # (A) 跨 perturb_type 聚合（严格符合你“对每一层”的表述）
    g_all = df_eps.groupby(["unit_type", "unit_id"], as_index=False).agg(
        delta_ppl_mean=("delta_ppl", "mean"),
        top1_flip_mean=("top1_flip_rate", "mean")
    )
    g_all = add_unit_label_and_order(g_all).sort_values("__sort").drop(columns="__sort")

    x = g_all["delta_ppl_mean"].to_numpy()
    y = g_all["top1_flip_mean"].to_numpy()
    rho = spearman_corr(x, y)

    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    ax.scatter(x, y)

    for _, r in g_all.iterrows():
        ax.annotate(
            r["unit_label"],
            (r["delta_ppl_mean"], r["top1_flip_mean"]),
            textcoords="offset points",
            xytext=(4, 3),
            ha="left",
            fontsize=9
        )

    ax.set_title(f"Global vs Local Metric Consistency — epsilon={EPS_TARGET:g}\nSpearman ρ = {rho:.3f}")
    ax.set_xlabel("mean(delta_ppl)")
    ax.set_ylabel("mean(top1_flip_rate)")
    ax.grid(True)

    save_fig(fig, out_dir, f"fig4_global_vs_local_scatter_aggAll_eps{EPS_TARGET:g}")
    plt.close(fig)

    # (B) 按 perturb_type 分开（可作为论文补充图或附录）
    g_pt = df_eps.groupby(["perturb_type", "unit_type", "unit_id"], as_index=False).agg(
        delta_ppl_mean=("delta_ppl", "mean"),
        top1_flip_mean=("top1_flip_rate", "mean")
    )
    g_pt = add_unit_label_and_order(g_pt)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for pt in ["additive", "scaling"]:
        s = g_pt[g_pt["perturb_type"] == pt]
        if s.empty:
            continue
        ax.scatter(s["delta_ppl_mean"], s["top1_flip_mean"], label=pt)

    ax.set_title(f"Global vs Local Metric Consistency (by perturb_type) — epsilon={EPS_TARGET:g}")
    ax.set_xlabel("mean(delta_ppl)")
    ax.set_ylabel("mean(top1_flip_rate)")
    ax.legend(frameon=False)
    ax.grid(True)

    save_fig(fig, out_dir, f"fig4_global_vs_local_scatter_byPT_eps{EPS_TARGET:g}")
    plt.close(fig)

# -----------------------------
# 11) 主函数：一键生成 Figure 1–4
# -----------------------------
def main():
    set_pub_style()
    ensure_dir(OUT_DIR)

    df = read_expA_csvs(EXP_A_CSV_GLOB)
    df_eps = filter_eps(df, EPS_TARGET)

    # 只保留你关心的 perturb_type（避免 expA 里混入其它类型影响）
    df_eps = df_eps[df_eps["perturb_type"].isin(["additive", "scaling"])].copy()
    if df_eps.empty:
        raise ValueError("epsilon 过滤后，additive/scaling 数据为空。")

    # Figure 1–4
    fig1_delta_ppl_bars(df_eps, OUT_DIR)
    fig2_top1_flip_bars(df_eps, OUT_DIR)
    fig3_additive_vs_scaling_scatter(df_eps, OUT_DIR)
    fig4_global_vs_local_scatter(df_eps, OUT_DIR)

    # 另外导出一个聚合表，便于你论文写数值引用
    agg = df_eps.groupby(["perturb_type", "unit_type", "unit_id"], as_index=False).agg(
        delta_ppl_mean=("delta_ppl", "mean"),
        delta_ppl_std=("delta_ppl", "std"),
        top1_flip_mean=("top1_flip_rate", "mean"),
        top1_flip_std=("top1_flip_rate", "std"),
        n=("top1_flip_rate", "count")
    )
    agg = add_unit_label_and_order(agg).sort_values(["perturb_type", "__sort"]).drop(columns="__sort")
    out_csv = os.path.join(OUT_DIR, f"expA_eps{EPS_TARGET:g}_agg_summary.csv")
    agg.to_csv(out_csv, index=False)
    print(f"[OK] Saved summary table: {out_csv}")

if __name__ == "__main__":
    main()
