import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

with open("results/phase1_causal_benchmark.json") as f:
    data = json.load(f)

df = pd.DataFrame(data["benchmark_rows"])
tau = np.array(data["tau_test"], dtype=float)
preds = data["preds"]
frac = np.linspace(0, 100, len(tau))

plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(1, 3, figsize=(18, 5.2), dpi=160)

# Panel A: Qini / Uplift Curves
ax[0].plot(frac, np.cumsum(tau[np.argsort(-tau)]), "k:", lw=1.6, label="Oracle")
styles = [
    ("Neural CFRNet (TARNet + MMD)", "#2a9d8f", "-", 2.5),
    ("T-Learner (XGBoost)", "#457b9d", "--", 2.0),
    ("S-Learner (XGBoost)", "#f4a261", "-.", 1.8),
    ("DR-Learner (AIPW + XGBoost)", "#6d597a", ":", 2.0),
    ("Predictive Baseline (Outcome-Only)", "#e63946", "-", 2.0),
]
for name, col, ls, lw in styles:
    ord_i = np.argsort(-np.array(preds[name]))
    ax[0].plot(frac, np.cumsum(tau[ord_i]), color=col, ls=ls, lw=lw, label=name.split(" (")[0])
ax[0].plot([0, 100], [0, tau.sum()], "gray", ls="--", lw=1.2, label="Random")
ax[0].axvline(30, color="#264653", ls="--", alpha=0.5)
ax[0].set(xlabel="Population Targeted (%)", ylabel="Cumulative True Uplift", title="A. Cumulative Uplift (Qini) Curves")
ax[0].legend(fontsize=8, loc="lower right")

# Panel B: PEHE & Sleeping Dogs
names = ["Pred\nBase", "S-Learn", "T-Learn", "DR-Learn", "CFRNet"]
x = np.arange(len(names))
w = 0.36
b1 = ax[1].bar(x - w/2, df["PEHE (↓)"], w, color="#457b9d", ec="k", lw=0.7)
ax[1].set_xticks(x)
ax[1].set_xticklabels(names, fontsize=8.5, fontweight="bold")
ax[1].set(ylabel="PEHE (↓)", ylim=(0, 2.8), title="B. CATE Error (PEHE) vs. Sleeping Dogs")
for b in b1:
    h = b.get_height()
    ax[1].text(b.get_x() + w/2, h + 0.06, f"{h:.2f}", ha="center", fontsize=8, fontweight="bold")

ax1b = ax[1].twinx()
b2 = ax1b.bar(x + w/2, df["Sleeping Dogs (%) (↓)"], w, color="#e76f51", alpha=0.85, ec="k", lw=0.7)
ax1b.set(ylabel="Sleeping Dogs (%) (↓)", ylim=(0, 44))
for b in b2:
    h = b.get_height()
    ax1b.text(b.get_x() + w/2, h + 0.8, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold", color="#b53d20")

# Panel C: Top-30% Policy Value
cols = ["#e63946", "#f4a261", "#457b9d", "#6d597a", "#2a9d8f"]
b3 = ax[2].bar(names, df["Top-30% Uplift (↑)"], 0.52, color=cols, ec="k", lw=0.8)
ax[2].set(ylabel="Mean Uplift @ Top-30% (↑)", ylim=(0, 1.8), title="C. Budget-Constrained Policy Value")
for b, (_, r) in zip(b3, df.iterrows()):
    h = b.get_height()
    ax[2].text(b.get_x() + b.get_width()/2, h + 0.04, f"{h:.2f}\n({r['Infer_ms']}ms)", ha="center", fontsize=8, fontweight="bold")

plt.tight_layout()
out = "assets/causal_uplift_benchmark.png"
plt.savefig(out, bbox_inches="tight")
print("Saved:", out)
