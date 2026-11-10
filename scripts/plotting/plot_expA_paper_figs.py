import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def _layer_label(unit_type: str, unit_id: int) -> str:
    if unit_type == "embedding":
        return "Emb"
    # unit_id for blocks is 0..11 in your runner
    return f"B{int(unit_id) + 1}"

def prepare_layer_order(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure a consistent layer ordering: Emb, B1..B12
    """
    df = df.copy()
    df["layer_label"] = df.apply(lambda r: _layer_label(r["unit_type"], r["unit_id"]), axis=1)

    # define order
    order = ["Emb"] + [f"B{i}" for i in range(1, 13)]
    df["layer_label"] = pd.Categorical(df["layer_label"], categories=order, ordered=True)
    return df.sort_values("layer_label")

def summarize(df: pd.DataFrame, metric: str) -> pd.DataFrame:
    g = (
        df.groupby(["unit_type", "unit_id", "perturb_type"], as_index=False)[metric]
          .agg(mean="mean", std="std", n="count")
    )
    g = prepare_layer_order(g)
    return g

def compute_shared_ylim(g: pd.DataFrame, pad_ratio: float = 0.08):
    """
    Compute a shared y-limit across additive/scaling for fair comparison.
    """
    y = g["mean"].to_numpy()
    e = np.nan_to_num(g["std"].to_numpy(), nan=0.0)
    lo = float(np.min(y - e))
    hi = float(np.max(y + e))

    # handle near-constant
    if np.isclose(lo, hi):
        lo -= 1.0
        hi += 1.0

    span = hi - lo
    lo -= pad_ratio * span
    hi += pad_ratio * span
    return lo, hi

def plot_two_panel_bar(g: pd.DataFrame, metric: str, title: str, ylabel: str, outpath: str):
    """
    Two-panel bar chart: left=additive, right=scaling.
    Shared y-limits for comparability.
    """
    # split
    g_add = g[g["perturb_type"] == "additive"].copy()
    g_scl = g[g["perturb_type"] == "scaling"].copy()

    # shared y limits computed over both
    lo, hi = compute_shared_ylim(pd.concat([g_add, g_scl], axis=0))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, sub, subtitle in [
        (axes[0], g_add, "(a) Additive"),
        (axes[1], g_scl, "(b) Scaling"),
    ]:
        x = np.arange(len(sub))
        ax.bar(x, sub["mean"].to_numpy(), yerr=sub["std"].to_numpy(), capsize=3)
        ax.set_xticks(x)
        ax.set_xticklabels(sub["layer_label"].astype(str).tolist(), rotation=0)
        ax.set_ylim(lo, hi)
        ax.set_title(subtitle)
        ax.set_xlabel("Layer")
        ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6)

    axes[0].set_ylabel(ylabel)
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.02, 1, 0.92])
    fig.savefig(outpath, dpi=300)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=False, default=r"D:\computer\4\bishe\LLM\results\expA_layer_rank\metrics.csv", help="Path to expA metrics.csv")
    parser.add_argument("--epsilon", type=float, default=1e-4, help="Filter epsilon")
    parser.add_argument("--outdir", type=str, default="figures/expA_paper_new")
    args = parser.parse_args()

    ensure_dir(args.outdir)

    df = pd.read_csv(args.csv)

    # Filter only Emb + Block layers (exclude attn/ffn if present)
    df = df[df["unit_type"].isin(["embedding", "block"])].copy()

    # Filter epsilon
    # Use isclose to avoid float string parse issues
    df = df[np.isclose(df["epsilon"].astype(float), float(args.epsilon))].copy()

    # Safety checks
    needed_cols = {"unit_type", "unit_id", "perturb_type", "delta_ppl", "top1_flip_rate"}
    missing = needed_cols - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    # Summaries
    g_ppl = summarize(df, "delta_ppl")
    g_flip = summarize(df, "top1_flip_rate")

    # Output paths
    out1 = os.path.join(args.outdir, f"fig2-4_delta_ppl_add_vs_scaling_eps{args.epsilon}.png")
    out2 = os.path.join(args.outdir, f"fig2-5_top1_flip_add_vs_scaling_eps{args.epsilon}.png")

    # Plot
    plot_two_panel_bar(
        g_ppl,
        metric="delta_ppl",
        title=f"Layer-wise Sensitivity (ΔPPL) at ε={args.epsilon:g}",
        ylabel="ΔPPL",
        outpath=out1,
    )
    plot_two_panel_bar(
        g_flip,
        metric="top1_flip_rate",
        title=f"Layer-wise Sensitivity (Top-1 flip rate) at ε={args.epsilon:g}",
        ylabel="Top-1 flip rate",
        outpath=out2,
    )

    print("Saved:")
    print(out1)
    print(out2)

if __name__ == "__main__":
    main()
