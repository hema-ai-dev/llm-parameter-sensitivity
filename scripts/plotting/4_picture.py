import json
import matplotlib.pyplot as plt
import numpy as np

paths = {
    # "Full-Train": "results/exp4_3/exp4_3_full_train/summary.json",
    # "Random-Frozen": "results/exp4_3/exp4_3_random_frozen/summary.json",
    # "Sensitive-Frozen": "results/exp4_3/exp4_3_sensitive_frozen/summary.json",
    "Full-Train": r"D:\computer\4\bishe\LLM\results\exp4_3\exp4_3_full_train\summary.json",
    "Random-Frozen": r"D:\computer\4\bishe\LLM\results\exp4_3\exp4_3_random_frozen\summary.json",
    "Sensitive-Frozen": r"D:\computer\4\bishe\LLM\results\exp4_3\exp4_3_sensitive_frozen\summary.json",
}

labels = []
ppls = []
times = []

for name, path in paths.items():
    with open(path, "r") as f:
        data = json.load(f)
    labels.append(name)
    ppls.append(data["eval_ppl"])
    times.append(data["train_runtime_sec"])

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(7,4))
plt.bar(x - width/2, ppls, width, label="Eval PPL")
plt.bar(x + width/2, times, width, label="Runtime (s)")

plt.xticks(x, labels, rotation=15)
plt.ylabel("Score")
plt.title("Exp-4.3: Effect of Different Parameter Freezing Strategies")
plt.legend()
plt.tight_layout()
plt.savefig("fig_4_5_freezing_comparison.png", dpi=200)
plt.close()
