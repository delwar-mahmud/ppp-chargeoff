"""
Draws the paper's three figures from the CSV and JSON files in results/. It does not need the SBA data.

Usage: python make_figures.py [--results results] [--out figures]
"""
import argparse, datetime as dt, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--out", default="figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
R = lambda f: os.path.join(a.results, f)
BLUE, ORANGE, GREY = "#1F5FA8", "#C4590A", "#5F6368"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
SHORT = {"Harvest Small Business Finance, LLC": "Harvest Small Business Finance", "BSD Capital, LLC dba Lendistry": "Lendistry (BSD Capital)",
         "Celtic Bank Corporation": "Celtic Bank", "KeyBank National Association": "KeyBank"}


def short(name):
    name = SHORT.get(name, name).split(", A Division of")[0]
    for x in (", National Association", ", LLC", ", Inc.", " Inc", ", Inc", " LLC", " Company", "The "):
        name = name.replace(x, "")
    return name.strip()


def letter(ax, s, dx):
    ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight="bold")


# Figure 1: the 25 largest lenders, raw and adjusted rates
L = pd.read_csv(R("lender_rates.csv"), dtype={"lender_id": str}, keep_default_na=False, na_values=[""])
top = L.nlargest(26, "n").copy()
j = top["lender"].str.startswith("JPMorgan")          # two main location numbers, combined
if j.sum() > 1:
    w = top[j]
    one = {"lender": "JPMorgan Chase Bank", "fintech": 0, "fintech_ext": 0, "n": w.n.sum(), "co": w.co.sum(),
           "rate": 100 * w.co.sum() / w.n.sum(), "adj": (w.adj * w.n).sum() / w.n.sum()}
    top = pd.concat([top[~j], pd.DataFrame([one])])
top = top.nlargest(25, "n").sort_values("rate").reset_index(drop=True)
STYLE = {"g": (BLUE, "o", "FinTech (Griffin et al., 2023)"), "w": (ORANGE, "^", "Wider FinTech list"), "o": (GREY, "s", "Other")}
fig, ax = plt.subplots(figsize=(5.75, 4.7))
for i, x in top.iterrows():
    c, m, _ = STYLE["g" if x.fintech else "w" if x.fintech_ext else "o"]
    ax.plot([x.rate, x.adj], [i, i], color=c, lw=.8, alpha=.55, zorder=1)
    ax.scatter(x.rate, i, s=26, color=c, marker=m, zorder=3)
    ax.scatter(x.adj, i, s=26, facecolor="white", edgecolor=c, marker=m, lw=1.1, zorder=2)
ax.set_yticks(range(len(top)), [short(n) for n in top.lender])
ax.set(xlim=(0, max(27, top.rate.max() + 1)), ylim=(-.8, len(top) - .2), xlabel="Loans charged off (%)")
h = [Line2D([], [], ls="", marker=STYLE[k][1], color=STYLE[k][0], ms=5, label=STYLE[k][2]) for k in "gwo"]
h += [Line2D([], [], ls="", marker="o", color="black", ms=5, label="Filled: raw rate"),
      Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="black", ms=5, label="Open: adjusted rate")]
ax.legend(handles=h, loc="lower right")
fig.savefig(os.path.join(a.out, "fig1_lenders.png")); plt.close(fig)

# Figure 2: different borrowers against the same borrower
q = json.load(open(R("movers_results.json")))["regressions"]["all_movers"]
fig, axs = plt.subplots(1, 2, figsize=(6.25, 2.9), sharex=True, sharey=True, gridspec_kw=dict(wspace=.08))
for ax, f, k, c, t, s in [(axs[0], "binned_across_borrowers.csv", "across_borrowers", GREY, "Different borrowers", "a"),
                          (axs[1], "binned_same_borrower.csv", "same_borrower", BLUE, "The same borrower at two lenders", "b")]:
    d, b = pd.read_csv(R(f)), q[k]["b"]
    xx = np.array([-19, 19])
    ax.plot(xx, b * xx, color=c, lw=1.4, zorder=1); ax.scatter(d.x, d.y, s=20, color=c, zorder=2)
    ax.axhline(0, color="#BBBBBB", lw=.6, zorder=0); ax.axvline(0, color="#BBBBBB", lw=.6, zorder=0)
    ax.set_title(t); letter(ax, s, -.16 if s == "a" else -.06)
    ax.text(18.5, -7.4, f"slope {b:.2f}", ha="right", color=c)
axs[0].set(xlabel="Lender risk (points)", ylabel="Charge-off rate, or its change\n(points, controls removed)", xlim=(-20.5, 20.5), ylim=(-8.4, 8.4))
axs[1].set_xlabel("Change in lender risk (points)")
fig.savefig(os.path.join(a.out, "fig2_same_borrower.png")); plt.close(fig)

# Figure 3: the rule of 4 March 2021
v = pd.read_csv(R("rule_volume_week.csv"))
e = pd.read_csv(R("rule_event_co_first_draw.csv"))
e["week"] = e["Coefficient"].str.extract(r"(\d+)$").astype(int)
e = pd.concat([e[["week", "Estimate", "Std. Error"]], pd.DataFrame({"week": [6], "Estimate": [0.0], "Std. Error": [0.0]})]).sort_values("week")
ft = v.one * v.fintech_share_one / 1000; ot = v.one / 1000 - ft
fig, axs = plt.subplots(2, 1, figsize=(6.25, 4.9), sharex=True, gridspec_kw=dict(hspace=.28, height_ratios=[1, 1.1]))
ax = axs[0]
ax.bar(v.week, ot, color="#A9ADB3", width=.78, label="Other lenders")
ax.bar(v.week, ft, bottom=ot, color=BLUE, width=.78, label="FinTech lenders", hatch="////", edgecolor="white", lw=0)
ax.set(ylim=(0, 1.09 * v.one.max() / 1000), ylabel="Loans a week\n(thousands)", title="Loans to one-person Schedule C borrowers"); ax.legend(loc="upper left"); letter(ax, "a", -.12)
ax = axs[1]
ax.axhline(0, color="#999999", lw=.7)
for m, c, mk in [(e.week < 8, GREY, "s"), (e.week >= 8, BLUE, "o")]:
    ax.errorbar(e.week[m], e.Estimate[m], yerr=1.96 * e["Std. Error"][m], fmt=mk, color=c, ms=4, lw=1, capsize=2)
ax.set(ylim=(-6.4, 8.2), ylabel="Points, against\nweek of 22 Feb", title="Their charge-off rate relative to small companies, same lender and week"); letter(ax, "b", -.12)
for x in axs:
    x.axvline(7.5, color="black", lw=.9, ls=(0, (4, 2)))
ax.text(7.7, .93, "rule in force", va="center", transform=ax.get_xaxis_transform())
tk = list(range(0, 20, 2)); d0 = dt.date(2021, 1, 11)
lab = [d0 + dt.timedelta(7 * k) for k in tk]
ax.set_xticks(tk, [f"{x.day} {x:%b}" for x in lab]); ax.set(xlabel="Week starting (2021)", xlim=(-.7, 19.7))
fig.savefig(os.path.join(a.out, "fig3_rule.png")); plt.close(fig)
print("wrote", sorted(os.listdir(a.out)))
