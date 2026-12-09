"""Plot observed and predicted demand from the saved summer audit examples. The audit
selects the dates before plotting so the charts follow the stated percentile rule.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

folder = Path(__file__).resolve().parents[1] / "results/summer_peaks"
with (folder / "example_curves.csv").open() as stream:
    records = list(csv.DictReader(stream))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
for ax, percentile in zip(axes, ("0.5", "0.9")):
    day = [r for r in records if r["percentile"] == percentile]
    for col, label, color, style in [
        ("ontario_demand_mw", "Observed demand", "#222222", "-"),
        ("Toronto raw", "Toronto only", "#aa641b", "--"),
        ("Three city degrees", "Three cities", "#16778a", "-"),
    ]:
        ax.plot([int(r["market_hour_ending"]) for r in day], [float(r[col]) for r in day],
                style, color=color, label=label, linewidth=2)
    ax.set_title(f"{day[0]['date']}   ·   P{int(float(percentile)*100)} day\n"
                 f"Three-city hourly MAE {float(day[0]['daily_mae']):,.0f} MW", fontsize=11)
    ax.set_xlabel("Market hour ending (fixed EST)")
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.grid(axis="y", alpha=.2)
axes[0].set_ylabel("Ontario demand (MW)")
axes[0].yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, .09, 1, 1))
fig.savefig(folder / "example_curves.png", dpi=180)
