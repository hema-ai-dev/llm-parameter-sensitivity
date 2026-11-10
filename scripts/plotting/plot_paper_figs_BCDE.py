import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -------------------------
# Helpers
# -------------------------
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def layer_label(unit_type: str, unit_id: int) -> str:
    if unit_type == "embedding":
        return "Emb"
    if unit_type == "block":
        return f"B{int(unit_id) + 1}"
    if unit_type in ("block_attn", "block_ffn"):
        return f"B{int(unit_id) + 1}"
    return f"{unit_type}:{unit_id}"

def ordered_layers(layers):
    order = ["Emb"] + [f"B{i}" for i in range(1, 13)]
    # Keep only those present, preserving canonical order
    return [x for x in order if x in set(layers)]

def ordered_eps(eps_list):
    return sorted([float(e) for e in eps_list])

def savefig(path: str):
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()

def filter_eps(df: pd.DataFrame, epsilon: float):
    return df[np.isclose(df["epsilon"].astype(float), float(epsilon))].copy()


# -------------------------
# Experiment B: epsilon sweep (heatmaps + curves)
# -------------------------
def plot_heatmap_layer_eps(df: pd.DataFrame, value_col: str, title: str, outpath: str):
    """
    Heatmap: rows=layers (Emb + B1..B12), cols=epsilon, values=mean(value_col)
    """
    d = df[df["unit_type"].isin(["embedding", "block"])].copy()
    d["layer"] = d.apply(lambda r: layer_label(r["unit_type"], r["unit_id"]), axis=1)

    pivot = (
        d.groupby(["layer", "epsilon"])[value_col]
         .mean()
         .reset_index()
         .pivot(index="layer", columns="epsilon", values=value_col)
    )

    # order
    pivot = pivot.reindex(index=ordered_layers(pivot.index.tolist()))
    pivot = pivot.reindex(columns=ordered_eps(pivot.columns.tolist()))

    plt.figure(figsize=(10, 5))
    plt.imshow(pivot.values, aspect="auto")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(range(len(pivot.columns)), [f"{c:g}" for c in pivot.columns], rotation=45)
    plt.colorbar()
    plt.title(title)
    plt.xlabel("epsilon")
    plt.ylabel("layer")
    savefig(outpath)

def plot_response_curves(df: pd.DataFrame, value_col: str, title: str, outpath: str, layers_to_plot=None):
    """
    Curves: x=epsilon, y=mean(value_col) for selected layers.
    """
    d = df[df["unit_type"].isin(["embedding", "block"])].copy()
    d["layer"] = d.apply(lambda r: layer_label(r["unit_type"], r["unit_id"]), axis=1)

    eps = ordered_eps(d["epsilon"].unique().tolist())

    # layer means per eps
    g = d.groupby(["layer", "epsilon"])[value_col].mean().reset_index()

    if layers_to_plot is None:
        # auto-pick: Emb + top-2 sensitive + bottom-2 (based on mid epsilon)
        mid_eps = eps[len(eps) // 2]
        mid = g[np.isclose(g["epsilon"].astype(float), mid_eps)].copy()
        mid = mid.sort_values(value_col, ascending=False)
        top2 = mid["layer"].tolist()[:2]
        bot2 = mid["layer"].tolist()[-2:]
        layers_to_plot = ["Emb"] + [x for x in top2 if x != "Emb"] + [x for x in bot2 if x != "Emb"]
        # de-dup preserve order
        seen = set()
        layers_to_plot = [x for x in layers_to_plot if not (x in seen or seen.add(x))]

    plt.figure(figsize=(8, 5))
    for layer in layers_to_plot:
        sub = g[g["layer"] == layer].copy()
        sub = sub.sort_values("epsilon")
        plt.plot(sub["epsilon"].astype(float), sub[value_col].astype(float), marker="o", label=layer)
    plt.xscale("log")
    plt.title(title)
    plt.xlabel("epsilon (log scale)")
    plt.ylabel(value_col)
    plt.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    plt.legend()
    savefig(outpath)


# -------------------------
# Experiment C: additive vs scaling (scatter per layer)
# -------------------------
def plot_scatter_add_vs_scaling(df: pd.DataFrame, value_col: str, title: str, outpath: str, epsilon: float):
    """
    For each layer: x=mean(additive), y=mean(scaling)
    """
    d = df[df["unit_type"].isin(["embedding", "block"])].copy()
    d = filter_eps(d, epsilon)
    d["layer"] = d.apply(lambda r: layer_label(r["unit_type"], r["unit_id"]), axis=1)

    g = d.groupby(["layer", "perturb_type"])[value_col].mean().reset_index()
    add = g[g["perturb_type"] == "additive"][["layer", value_col]].rename(columns={value_col: "x"})
    scl = g[g["perturb_type"] == "scaling"][["layer", value_col]].rename(columns={value_col: "y"})
    m = pd.merge(add, scl, on="layer", how="inner")

    plt.figure(figsize=(6, 6))
    plt.scatter(m["x"], m["y"])
    # identity line
    lo = min(m["x"].min(), m["y"].min())
    hi = max(m["x"].max(), m["y"].max())
    plt.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1)

    plt.title(title)
    plt.xlabel(f"{value_col} (additive)")
    plt.ylabel(f"{value_col} (scaling)")
    plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)

    # annotate Emb if present
    if "Emb" in set(m["layer"]):
        emb = m[m["layer"] == "Emb"].iloc[0]
        plt.annotate("Emb", (emb["x"], emb["y"]), textcoords="offset points", xytext=(6, 6))

    savefig(outpath)


# -------------------------
# Experiment D: global vs local consistency
# -------------------------
def plot_scatter_global_vs_local(df: pd.DataFrame, x_col: str, y_col: str, title: str, outpath: str, epsilon: float):
    d = df[df["unit_type"].isin(["embedding", "block"])].copy()
    d = filter_eps(d, epsilon)
    d["layer"] = d.apply(lambda r: layer_label(r["unit_type"], r["unit_id"]), axis=1)

    # average over perturb types + runs, or keep separate? here: average over both perturb types for a single point per layer
    g = d.groupby(["layer"])[[x_col, y_col]].mean().reset_index()

    plt.figure(figsize=(6, 6))
    plt.scatter(g[x_col], g[y_col])
    plt.title(title)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)

    # annotate Emb if present
    if "Emb" in set(g["layer"]):
        emb = g[g["layer"] == "Emb"].iloc[0]
        plt.annotate("Emb", (emb[x_col], emb[y_col]), textcoords="offset points", xytext=(6, 6))

    savefig(outpath)


# -------------------------
# Experiment E: Attn vs FFN (bar + heatmap)
# -------------------------
def plot_attn_ffn_grouped_bar(df: pd.DataFrame, value_col: str, title: str, outpath: str, epsilon: float, perturb_type: str):
    """
    Grouped bars per layer: Attn vs FFN (mean±std)
    """
    d = df[df["unit_type"].isin(["block_attn", "block_ffn"])].copy()
    d = filter_eps(d, epsilon)
    d = d[d["perturb_type"] == perturb_type].copy()
    d["layer"] = d.apply(lambda r: layer_label(r["unit_type"], r["unit_id"]), axis=1)
    d["module"] = d["unit_type"].map({"block_attn": "Attn", "block_ffn": "FFN"})

    g = d.groupby(["layer", "module"])[value_col].agg(["mean", "std"]).reset_index()
    layers = ordered_layers(g["layer"].unique().tolist())
    g["layer"] = pd.Categorical(g["layer"], categories=layers, ordered=True)
    g = g.sort_values(["layer", "module"])

    # build arrays
    means_attn = g[g["module"] == "Attn"].set_index("layer")["mean"].reindex(layers).to_numpy()
    stds_attn  = g[g["module"] == "Attn"].set_index("layer")["std"].reindex(layers).to_numpy()
    means_ffn  = g[g["module"] == "FFN"].set_index("layer")["mean"].reindex(layers).to_numpy()
    stds_ffn   = g[g["module"] == "FFN"].set_index("layer")["std"].reindex(layers).to_numpy()

    x = np.arange(len(layers))
    width = 0.38

    plt.figure(figsize=(12, 5))
    plt.bar(x - width/2, means_attn, width, yerr=stds_attn, capsize=3, label="Attn")
    plt.bar(x + width/2, means_ffn,  width, yerr=stds_ffn,  capsize=3, label="FFN")
    plt.xticks(x, layers)
    plt.xlabel("layer")
    plt.ylabel(value_col)
    plt.title(title)
    plt.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.6)
    plt.legend()
    savefig(outpath)

def plot_attn_ffn_heatmap(df: pd.DataFrame, value_col: str, title: str, outpath: str, epsilon: float, perturb_type: str):
    """
    Heatmap: rows=layers, cols={Attn, FFN}, values=mean(value_col)
    """
    d = df[df["unit_type"].isin(["block_attn", "block_ffn"])].copy()
    d = filter_eps(d, epsilon)
    d = d[d["perturb_type"] == perturb_type].copy()
    d["layer"] = d.apply(lambda r: layer_label(r["unit_type"], r["unit_id"]), axis=1)
    d["module"] = d["unit_type"].map({"block_attn": "Attn", "block_ffn": "FFN"})

    pivot = (
        d.groupby(["layer", "module"])[value_col].mean().reset_index()
         .pivot(index="layer", columns="module", values=value_col)
    )
    layers = ordered_layers(pivot.index.tolist())
    pivot = pivot.reindex(index=layers)
    pivot = pivot.reindex(columns=["Attn", "FFN"])

    plt.figure(figsize=(5, 5))
    plt.imshow(pivot.values, aspect="auto")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(range(len(pivot.columns)), pivot.columns)
    plt.colorbar()
    plt.title(title)
    plt.xlabel("module")
    plt.ylabel("layer")
    savefig(outpath)


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expB_csv", type=str, default="D:/computer/4/bishe/LLM/results/expB_eps_sweep/metrics.csv")
    parser.add_argument("--expA_csv", type=str, default="D:/computer/4/bishe/LLM/results/expA_layer_rank/metrics.csv")
    parser.add_argument("--expE_csv", type=str, default="D:/computer/4/bishe/LLM/results/expE_attn_ffn/metrics.csv")
    parser.add_argument("--outdir", type=str, default="figures/paper")
    parser.add_argument("--epsilon_fixed", type=float, default=1e-4, help="epsilon used for C/D and fixed-eps plots")
    parser.add_argument("--perturb_type_E", type=str, default="additive", choices=["additive", "scaling"])
    args = parser.parse_args()

    ensure_dir(args.outdir)

    # ----------------- B: heatmaps + curves -----------------
    if os.path.exists(args.expB_csv):
        dfB = pd.read_csv(args.expB_csv)
        for ptype in sorted(dfB["perturb_type"].unique()):
            d = dfB[dfB["perturb_type"] == ptype].copy()
            plot_heatmap_layer_eps(
                d, "delta_ppl",
                title=f"Heatmap ΔPPL (layers × ε) [{ptype}]",
                outpath=os.path.join(args.outdir, f"fig2-6_heat_deltappl_{ptype}.png"),
            )
            plot_heatmap_layer_eps(
                d, "top1_flip_rate",
                title=f"Heatmap Top-1 flip (layers × ε) [{ptype}]",
                outpath=os.path.join(args.outdir, f"fig2-7_heat_flip_{ptype}.png"),
            )
            plot_response_curves(
                d, "delta_ppl",
                title=f"Response curves ΔPPL vs ε [{ptype}] (selected layers)",
                outpath=os.path.join(args.outdir, f"fig2-8_curves_deltappl_{ptype}.png"),
            )
    else:
        print(f"[Skip B] Not found: {args.expB_csv}")

    # ----------------- C & D: use expA -----------------
    if os.path.exists(args.expA_csv):
        dfA = pd.read_csv(args.expA_csv)

        # C: additive vs scaling scatter (ΔPPL)
        plot_scatter_add_vs_scaling(
            dfA, "delta_ppl",
            title=f"Additive vs Scaling consistency (ΔPPL) at ε={args.epsilon_fixed:g}",
            outpath=os.path.join(args.outdir, "fig2-9_scatter_add_vs_scaling_deltappl.png"),
            epsilon=args.epsilon_fixed,
        )

        # (optional) C for top1 flip
        plot_scatter_add_vs_scaling(
            dfA, "top1_flip_rate",
            title=f"Additive vs Scaling consistency (Top-1 flip) at ε={args.epsilon_fixed:g}",
            outpath=os.path.join(args.outdir, "fig2-9b_scatter_add_vs_scaling_flip.png"),
            epsilon=args.epsilon_fixed,
        )

        # D: global vs local
        plot_scatter_global_vs_local(
            dfA, x_col="delta_ppl", y_col="top1_flip_rate",
            title=f"Global vs Local consistency (ΔPPL vs Top-1 flip) at ε={args.epsilon_fixed:g}",
            outpath=os.path.join(args.outdir, "fig2-10_scatter_global_vs_local.png"),
            epsilon=args.epsilon_fixed,
        )
    else:
        print(f"[Skip C/D] Not found: {args.expA_csv}")

    # ----------------- E: Attn vs FFN -----------------
    if os.path.exists(args.expE_csv):
        dfE = pd.read_csv(args.expE_csv)

        # If multiple epsilons exist, use the fixed one if present; otherwise use the first.
        eps_list = sorted([float(e) for e in dfE["epsilon"].unique().tolist()])
        epsE = args.epsilon_fixed if any(np.isclose(eps_list, args.epsilon_fixed)) else eps_list[0]

        plot_attn_ffn_grouped_bar(
            dfE, "delta_ppl",
            title=f"Attn vs FFN sensitivity (ΔPPL) [{args.perturb_type_E}] at ε={epsE:g}",
            outpath=os.path.join(args.outdir, f"fig2-11_bar_attn_ffn_deltappl_{args.perturb_type_E}_eps{epsE:g}.png"),
            epsilon=epsE,
            perturb_type=args.perturb_type_E,
        )

        plot_attn_ffn_heatmap(
            dfE, "delta_ppl",
            title=f"Heatmap Attn/FFN (ΔPPL) [{args.perturb_type_E}] at ε={epsE:g}",
            outpath=os.path.join(args.outdir, f"fig2-12_heat_attn_ffn_deltappl_{args.perturb_type_E}_eps{epsE:g}.png"),
            epsilon=epsE,
            perturb_type=args.perturb_type_E,
        )

        # Optional: do the same for Top-1 flip
        plot_attn_ffn_grouped_bar(
            dfE, "top1_flip_rate",
            title=f"Attn vs FFN sensitivity (Top-1 flip) [{args.perturb_type_E}] at ε={epsE:g}",
            outpath=os.path.join(args.outdir, f"fig2-11b_bar_attn_ffn_flip_{args.perturb_type_E}_eps{epsE:g}.png"),
            epsilon=epsE,
            perturb_type=args.perturb_type_E,
        )
    else:
        print(f"[Skip E] Not found: {args.expE_csv}")

    print(f"Done. Figures saved to: {args.outdir}")


if __name__ == "__main__":
    main()
