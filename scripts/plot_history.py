"""Regenerate figures from archived measurements and re-evaluated rankings."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read(path):
    with path.open(encoding='utf-8') as f: return list(csv.DictReader(f))


root = Path(__file__).resolve().parents[1]
out = root/'docs/figures'
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
rows = read(root/'results/reanalysis/comparison.csv')
labels = ['Gradient norm', 'Linear proxy', 'Calibration .2', 'Calibration .5', 'Calibration .8']
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
for ax, key, title in zip(axes, ['spearman', 'recall@5'], ['Spearman (ties averaged)', 'Recall@5 (13-unit universe)']):
    values = [float(r[key]) for r in rows]
    ax.barh(labels[::-1], values[::-1], color=['#578a9e' if i < 2 else '#b58b55' for i in range(5)][::-1])
    ax.set_xlim(0, 1.12)
    ax.set_title(title)
    for i,v in enumerate(values[::-1]): ax.text(v+.015, i, f'{v:.3f}', va='center')
fig.suptitle('Historical rankings re-evaluated | no model rerun', fontsize=13)
fig.savefig(out/'historical_comparison.png', dpi=180)
plt.close(fig)
rows = read(root/'results/reanalysis/truth_summary.csv')
fig, ax = plt.subplots(figsize=(9, 4.8), layout='constrained')
names = [r['unit'] for r in rows]
ax.errorbar(range(len(rows)), [float(r['delta_ppl_mean']) for r in rows],
            yerr=[float(r['delta_ppl_std']) for r in rows], fmt='o', color='#315b72', capsize=4)
ax.axhline(0, color='#888', linewidth=.7)
ax.set_xticks(range(len(rows)), names, rotation=45, ha='right')
ax.set_ylabel('Signed delta PPL, mean +/- sample SD')
ax.set_title('Historical perturbation variability | additive, epsilon=1e-4, 5 runs')
fig.savefig(out/'historical_variability.png', dpi=180)
plt.close(fig)
print('Generated historical figures')
