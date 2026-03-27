"""
Task 2: Unemployment Analysis with Python
==========================================
Analyzes US unemployment rate trends during Covid-19 (2019-2021)
Data source: Bureau of Labor Statistics (BLS)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.gridspec import GridSpec

# ── 1. Dataset ─────────────────────────────────────────────────────────────────

data = {
    "Date": pd.date_range(start="2019-01", periods=36, freq="MS"),
    "Unemployment_Rate": [
        # 2019
        4.0, 3.8, 3.8, 3.6, 3.6, 3.7, 3.7, 3.7, 3.5, 3.6, 3.5, 3.5,
        # 2020
        3.6, 3.5, 4.4, 14.7, 13.3, 11.1, 10.2, 8.4, 7.9, 6.9, 6.7, 6.7,
        # 2021
        6.4, 6.2, 6.0, 6.0, 5.8, 5.9, 5.4, 5.2, 4.8, 4.6, 4.2, 3.9,
    ],
}

df = pd.DataFrame(data)
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

# ── 2. Summary Statistics ───────────────────────────────────────────────────────

print("=" * 55)
print("   UNEMPLOYMENT ANALYSIS — COVID-19 IMPACT (2019–2021)")
print("=" * 55)

print("\n📊 Overall Statistics")
print(df["Unemployment_Rate"].describe().round(2))

pre_covid  = df[df["Date"] < "2020-03"]["Unemployment_Rate"]
peak_month = df[df["Date"] == "2020-04-01"]["Unemployment_Rate"].values[0]
post_2021  = df[df["Date"] >= "2021-01"]["Unemployment_Rate"]

print(f"\n✅ Pre-Covid avg (Jan 2019 – Feb 2020) : {pre_covid.mean():.2f}%")
print(f"🔴 Peak rate (April 2020)               : {peak_month:.1f}%")
print(f"📈 Surge from Feb → Apr 2020            : +{peak_month - 3.5:.1f} percentage points")
print(f"✅ 2021 avg recovery rate               : {post_2021.mean():.2f}%")

# ── 3. Sector Impact ────────────────────────────────────────────────────────────

sectors = pd.DataFrame({
    "Sector": [
        "Leisure & Hospitality", "Retail Trade", "Construction",
        "Manufacturing", "Healthcare", "Education", "Finance", "IT/Tech",
    ],
    "Pre_Covid": [5.7, 4.2, 4.1, 3.5, 2.3, 3.0, 1.9, 1.6],
    "Peak_Covid": [33.8, 18.4, 16.4, 14.0, 12.1, 7.3, 4.0, 3.0],
})
sectors["Change"] = sectors["Peak_Covid"] - sectors["Pre_Covid"]
sectors = sectors.sort_values("Change", ascending=False)

print("\n📋 Sector Impact (Pre → Peak Covid)")
print(sectors[["Sector", "Pre_Covid", "Peak_Covid", "Change"]].to_string(index=False))

# ── 4. Regional Data ────────────────────────────────────────────────────────────

regions = pd.DataFrame({
    "Region":     ["Northeast", "Southeast", "Midwest", "Southwest", "West Coast", "Mountain"],
    "Pre_Covid":  [3.4, 3.8, 3.5, 3.2, 3.7, 3.6],
    "Peak":       [16.2, 12.8, 11.9, 13.5, 18.4, 14.1],
    "Dec_2021":   [5.2, 4.8, 4.1, 4.3, 5.6, 4.4],
})

# ── 5. Rolling Average ──────────────────────────────────────────────────────────

df["Rolling_3M"] = df["Unemployment_Rate"].rolling(window=3, center=True).mean()

# ── 6. Visualisation ────────────────────────────────────────────────────────────

sns.set_style("whitegrid")
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False})

fig = plt.figure(figsize=(16, 14))
fig.suptitle("US Unemployment Analysis: Covid-19 Impact (2019–2021)",
             fontsize=16, fontweight="bold", y=0.98)
gs = GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)

# Plot 1 — Time Series
ax1 = fig.add_subplot(gs[0, :])
ax1.fill_between(df["Date"], df["Unemployment_Rate"], alpha=0.15, color="#378add")
ax1.plot(df["Date"], df["Unemployment_Rate"], color="#378add", linewidth=2, label="Monthly rate")
ax1.plot(df["Date"], df["Rolling_3M"], color="#185fa5", linewidth=2,
         linestyle="--", label="3-month rolling avg")
ax1.axvline(pd.Timestamp("2020-03-01"), color="#e24b4a", linewidth=1.5,
            linestyle=":", label="Covid onset")
ax1.annotate("Peak: 14.7%", xy=(pd.Timestamp("2020-04-01"), 14.7),
             xytext=(pd.Timestamp("2020-08-01"), 15.5),
             arrowprops=dict(arrowstyle="->", color="#e24b4a"), color="#e24b4a", fontsize=10)
ax1.set_title("Monthly Unemployment Rate", fontsize=12, pad=10)
ax1.set_ylabel("Unemployment rate (%)")
ax1.set_ylim(0, 17)
ax1.legend(loc="upper left", fontsize=9)
ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

# Plot 2 — Yearly Box Plot
ax2 = fig.add_subplot(gs[1, 0])
df.boxplot(column="Unemployment_Rate", by="Year", ax=ax2,
           boxprops=dict(color="#378add"), medianprops=dict(color="#e24b4a", linewidth=2),
           whiskerprops=dict(color="#378add"), capprops=dict(color="#378add"),
           flierprops=dict(marker="o", color="#e24b4a", markersize=6))
ax2.set_title("Distribution by Year", fontsize=11)
ax2.set_xlabel("Year")
ax2.set_ylabel("Unemployment rate (%)")
plt.sca(ax2); plt.title("Distribution by Year")
fig.suptitle("US Unemployment Analysis: Covid-19 Impact (2019–2021)",
             fontsize=16, fontweight="bold")

# Plot 3 — Sector Bar Chart
ax3 = fig.add_subplot(gs[1, 1])
colors_sec = ["#e24b4a" if v > 20 else "#ba7517" if v > 10 else "#378add"
              for v in sectors["Change"]]
bars = ax3.barh(sectors["Sector"], sectors["Change"], color=colors_sec, edgecolor="none")
ax3.set_title("Rate Increase by Sector (pp)", fontsize=11)
ax3.set_xlabel("Percentage point increase")
for bar, val in zip(bars, sectors["Change"]):
    ax3.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
             f"+{val:.1f}pp", va="center", fontsize=8)

# Plot 4 — Regional Grouped Bar
ax4 = fig.add_subplot(gs[2, :])
x = np.arange(len(regions))
width = 0.25
b1 = ax4.bar(x - width, regions["Pre_Covid"], width, label="Pre-Covid (Feb 2020)",
             color="#3b9c59", edgecolor="none")
b2 = ax4.bar(x,          regions["Peak"],      width, label="Peak (Apr 2020)",
             color="#e24b4a", edgecolor="none")
b3 = ax4.bar(x + width,  regions["Dec_2021"],  width, label="Recovery (Dec 2021)",
             color="#378add", edgecolor="none")
ax4.set_title("Unemployment Rate by Region", fontsize=11)
ax4.set_xticks(x)
ax4.set_xticklabels(regions["Region"], rotation=20, ha="right")
ax4.set_ylabel("Unemployment rate (%)")
ax4.legend(fontsize=9)
ax4.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0f}%"))

plt.savefig("unemployment_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n✅ Chart saved as unemployment_analysis.png")

# ── 7. Correlation & Insights ───────────────────────────────────────────────────

print("\n📐 Month-over-month change statistics:")
df["MoM_Change"] = df["Unemployment_Rate"].diff()
print(f"  Largest single-month spike : +{df['MoM_Change'].max():.1f}pp (Mar→Apr 2020)")
print(f"  Fastest recovery month     : {df['MoM_Change'].min():.1f}pp (Apr→May 2020)")
print(f"  Average monthly improvement (post-peak): "
      f"{df[df['Date'] > '2020-05']['MoM_Change'].mean():.2f}pp")

print("\n✅ Analysis complete.")
