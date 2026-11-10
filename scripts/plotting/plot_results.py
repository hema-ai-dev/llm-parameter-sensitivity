# scripts/plot_results.py
import os
import argparse
import pandas as pd
import matplotlib.pyplot as plt

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)

def plot_bar(df, outpath, ycol, title, group_cols=("unit_type","unit_id")):
    g = df.groupby(list(group_cols))[ycol].agg(["mean","std"]).reset_index()
    # label
    def mk_label(r):
        if r["unit_type"] == "embedding":
            return "Emb"
        return f'{r["unit_type"]}:{int(r["unit_id"])}'
    g["label"] = g.apply(mk_label, axis=1)

    plt.figure()
    plt.bar(g["label"], g["mean"], yerr=g["std"])
    plt.xticks(rotation=90)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_scatter(df, outpath, xcol, ycol, title):
    plt.figure()
    plt.scatter(df[xcol], df[ycol])
    plt.xlabel(xcol)
    plt.ylabel(ycol)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def plot_heatmap(df, outpath, value_col, title):
    # unit_id rows, epsilon cols; restrict to block only for readability
    d = df[df["unit_type"].isin(["block","embedding"])].copy()
    d["unit_label"] = d.apply(lambda r: "Emb" if r["unit_type"]=="embedding" else f'B{int(r["unit_id"])+1}', axis=1)
    pivot = d.groupby(["unit_label","epsilon"])[value_col].mean().reset_index().pivot(index="unit_label", columns="epsilon", values=value_col)

    plt.figure()
    plt.imshow(pivot.values, aspect="auto")
    plt.yticks(range(len(pivot.index)), pivot.index)
    plt.xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns], rotation=45)
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", type=str, required=True, help="e.g. results/expB_eps_sweep")
    args = parser.parse_args()

    csv_path = os.path.join(args.exp_dir, "metrics.csv")
    df = pd.read_csv(csv_path)

    fig_dir = os.path.join("figures", os.path.basename(args.exp_dir))
    ensure_dir(fig_dir)

    # Example plots: adjust as needed per experiment
    # 1) Bar charts for delta_ppl and flip_rate for a fixed epsilon
    for ptype in sorted(df["perturb_type"].unique()):
        d = df[df["perturb_type"] == ptype]
        # if multiple epsilons, take the mid one for bar
        eps_list = sorted(d["epsilon"].unique())
        eps = eps_list[len(eps_list)//2]
        d_eps = d[d["epsilon"] == eps]

        plot_bar(d_eps, os.path.join(fig_dir, f"bar_delta_ppl_{ptype}_eps{eps}.png"),
                 ycol="delta_ppl", title=f"Layer sensitivity (ΔPPL) [{ptype}] ε={eps}")
        plot_bar(d_eps, os.path.join(fig_dir, f"bar_flip_rate_{ptype}_eps{eps}.png"),
                 ycol="top1_flip_rate", title=f"Layer sensitivity (Top1 flip) [{ptype}] ε={eps}")

    # 2) Heatmaps (if multiple epsilons)
    if len(df["epsilon"].unique()) > 1:
        for ptype in sorted(df["perturb_type"].unique()):
            d = df[df["perturb_type"] == ptype]
            plot_heatmap(d, os.path.join(fig_dir, f"heat_delta_ppl_{ptype}.png"),
                         value_col="delta_ppl", title=f"Heatmap ΔPPL [{ptype}]")
            plot_heatmap(d, os.path.join(fig_dir, f"heat_flip_rate_{ptype}.png"),
                         value_col="top1_flip_rate", title=f"Heatmap Top1 flip [{ptype}]")

    # 3) Global vs local scatter (using layer means)
    layer_mean = df.groupby(["unit_type","unit_id","perturb_type","epsilon"])[["delta_ppl","top1_flip_rate"]].mean().reset_index()
    plot_scatter(layer_mean, os.path.join(fig_dir, "scatter_deltappl_vs_flip.png"),
                 xcol="delta_ppl", ycol="top1_flip_rate", title="ΔPPL vs Top1 flip (layer means)")

    print(f"Saved figures to {fig_dir}")

if __name__ == "__main__":
    main()

"""
python scripts/plot_results.py --exp_dir results/expB_eps_sweep
"""