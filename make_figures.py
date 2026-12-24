"""
Draws the paper's three figures from the CSV files in results/. It does not need the SBA data.

Usage: python make_figures.py [--results results] [--out figures]
"""
import argparse, datetime as dt, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

BLUE, ORANGE, GREY = "#1F5FA8", "#C4590A", "#5F6368"
RC = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
      "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400, "savefig.bbox": "tight"}
SHORT = {"Harvest Small Business Finance, LLC": "Harvest Small Business Finance", "BSD Capital, LLC dba Lendistry": "Lendistry (BSD Capital)", "Celtic Bank Corporation": "Celtic Bank", "KeyBank National Association": "KeyBank"}
WIDER = {"customers bank", "bsd capital", "leader bank"}
TEN = {"harvest small business finance", "cross river bank", "benworth capital", "capital plus financial", "prestamos cdfi", "bsd capital", "fountainhead sbf", "kabbage", "customers bank", "itria ventures"}
NAMES = {"harvest small business finance": ("Harvest", 0, -14, "center"), "benworth capital": ("Benworth", 0, -13, "center"), "bsd capital": ("Lendistry", 9, 5, "left"), "fountainhead sbf": ("Fountainhead", 0, -16, "center"),
         "kabbage": ("Kabbage", 8, -2, "left"), "customers bank": ("Customers", 9, -2, "left"), "cross river bank": ("Cross River", 10, -2, "left"), "leader bank": ("Leader", 7, 0, "left"), "capital plus financial": ("Capital Plus", 8, -4, "left"),
         "itria ventures": ("Itria", -8, -2, "right"), "prestamos cdfi": ("Prestamos", -6, -3, "right"), "bank america": ("Bank of America", -7, 14, "center")}


def short(name):
    name = SHORT.get(name, name).split(", A Division of")[0]
    for x in (", National Association", ", LLC", ", Inc.", " Inc", ", Inc", " LLC", " Company", "The "):
        name = name.replace(x, "")
    return name.strip()


def letter(ax, s, dx):
    ax.text(dx, 1.03, s, transform=ax.transAxes, fontsize=10, fontweight="bold")


def lenders(R):
    """Figure 1: the 25 largest lenders, raw and adjusted rates."""
    L = pd.read_csv(R("lender_rates.csv"), dtype={"lender_id": str}, keep_default_na=False, na_values=[""])
    top = L.nlargest(26, "n").copy()
    j = top["lender"].str.startswith("JPMorgan")          # two main location numbers, combined
    if j.sum() > 1:
        w = top[j]
        one = {"lender": "JPMorgan Chase Bank", "fintech": 0, "fintech_ext": 0, "n": w.n.sum(), "co": w.co.sum(), "rate": 100 * w.co.sum() / w.n.sum(), "adj": (w.adj * w.n).sum() / w.n.sum()}
        top = pd.concat([top[~j], pd.DataFrame([one])])
    top = top.nlargest(25, "n").sort_values("rate").reset_index(drop=True)
    style = {"g": (BLUE, "o", "FinTech (Griffin et al., 2021)"), "w": (ORANGE, "^", "Wider FinTech list"), "o": (GREY, "s", "Other")}
    fig, ax = plt.subplots(figsize=(5.75, 4.7))
    for i, x in top.iterrows():
        c, m, _ = style["g" if x.fintech else "w" if x.fintech_ext else "o"]
        ax.plot([x.rate, x.adj], [i, i], color=c, lw=.8, alpha=.55, zorder=1)
        ax.scatter(x.rate, i, s=26, color=c, marker=m, zorder=3)
        ax.scatter(x.adj, i, s=26, facecolor="white", edgecolor=c, marker=m, lw=1.1, zorder=2)
    ax.set_yticks(range(len(top)), [short(n) for n in top.lender])
    ax.set(xlim=(0, max(27, top.rate.max() + 1)), ylim=(-.8, len(top) - .2), xlabel="Loans charged off (%)")
    h = [Line2D([], [], ls="", marker=style[k][1], color=style[k][0], ms=5, label=style[k][2]) for k in "gwo"]
    h += [Line2D([], [], ls="", marker="o", color="black", ms=5, label="Filled: raw rate"), Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="black", ms=5, label="Open: adjusted rate")]
    ax.legend(handles=h, loc="lower right")
    return fig


def lender_part(R, within=.135, across=.406):
    """Figure 2: change in failure by change in lender risk, and each large lender's own effect."""
    d, e = pd.read_csv(R("shape_within.csv")), pd.read_csv(R("lender_effects_groups.csv"))
    fig, (a, c) = plt.subplots(1, 2, figsize=(7.1, 3.5), gridspec_kw=dict(wspace=.27, width_ratios=[1, 1.25]))
    x = np.array([-29, 28])
    ref = np.average(d.within - within * d.d_r, weights=d.n)          # lines pass through the loan-weighted centre of the bins
    a.plot(x, ref + across * x, color=GREY, lw=1.1, ls=(0, (4, 2)), zorder=1)
    a.plot(x, ref + within * x, color=BLUE, lw=1.4, zorder=1)
    a.errorbar(d.d_r, d.within, yerr=1.96 * d.se, fmt="o", color=BLUE, ms=3.6, lw=.9, capsize=1.8, zorder=2)
    a.axhline(0, color="#BBBBBB", lw=.6, zorder=0); a.axvline(0, color="#BBBBBB", lw=.6, zorder=0)
    a.text(12, 8.6, "different borrowers", ha="right", color=GREY, fontsize=8); a.text(29.5, -1.0, "same borrower", ha="right", va="top", color=BLUE, fontsize=8)
    a.set(xlabel="Change in lender risk (points)", ylabel="Change in charge-off rate (points)", xlim=(-30.5, 30.5), ylim=(-12.5, 12.5), title="Moves between lenders"); letter(a, "a", -.2)
    t = e.ln.isin(TEN)
    for m, col, mk in ((~t, GREY, "s"), (t, ORANGE, "o")):
        c.scatter(e.r[m], e.common[m], s=8 + e.n[m] / 1500, color=col, alpha=.75, marker=mk, lw=.5, edgecolor="white", zorder=2)
    for _, z in e.iterrows():
        if z.ln in NAMES:
            s, dx, dy, ha = NAMES[z.ln]
            c.annotate(s, (z.r, z.common), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7)
    c.axhline(0, color="#999999", lw=.7, zorder=0)
    c.set(xlabel="Lender risk (points)", ylabel="Lender's own effect (points)", xlim=(-13, 33), ylim=(-6, 9.6), title="The 40 largest lenders"); letter(c, "b", -.13)
    h = [Line2D([], [], ls="", marker="o", color=ORANGE, ms=5, label="Ten lenders with most charge-offs"), Line2D([], [], ls="", marker="s", color=GREY, ms=5, label="Others")]
    c.legend(handles=h, loc="upper right", borderaxespad=0, handletextpad=.3, fontsize=7)
    return fig


def rule(R):
    """Figure 3: the rule of 4 March 2021."""
    v = pd.read_csv(R("rule_volume_week.csv"))
    def ev(f):
        e = pd.read_csv(R(f)); e["week"] = e["Coefficient"].str.extract(r"(\d+)$").astype(int)
        return pd.concat([e[["week", "Estimate", "Std. Error"]], pd.DataFrame({"week": [3], "Estimate": [0.0], "Std. Error": [0.0]})]).sort_values("week")
    ft = v.one * v.fintech_share_one / 1000; ot = v.one / 1000 - ft
    fig, axs = plt.subplots(2, 1, figsize=(6.25, 5.2), sharex=True, gridspec_kw=dict(hspace=.26, height_ratios=[1, 1.35]))
    ax = axs[0]
    ax.bar(v.week, ot, color="#A9ADB3", width=.78, label="Other lenders")
    ax.bar(v.week, ft, bottom=ot, color=BLUE, width=.78, label="FinTech lenders", hatch="////", edgecolor="white", lw=0)
    ax.set(ylim=(0, 1.09 * v.one.max() / 1000), ylabel="Loans a week\n(thousands)", title="Loans to one-person Schedule C borrowers"); ax.legend(loc="upper left"); letter(ax, "a", -.12)
    ax = axs[1]; ax.axhline(0, color="#999999", lw=.7)
    for f, c, mk, dx, face, lab in (("rule_event_feb_no_lender_first.csv", ORANGE, "s", .16, "white", "Without lender effects"), ("rule_event_feb_lender_first.csv", BLUE, "o", -.16, BLUE, "Same lender and week")):
        e = ev(f)
        ax.errorbar(e.week + dx, e.Estimate, yerr=1.96 * e["Std. Error"], fmt=mk, color=c, markerfacecolor=face, ms=4, lw=1, capsize=1.8, label=lab)
    ax.set(ylim=(-6, 27), ylabel="Points, against the\nweek of 1 February", title="Their charge-off rate relative to small companies"); letter(ax, "b", -.12)
    ax.legend(loc="upper left", reverse=True)
    for x in axs: x.axvline(7.5, color="black", lw=.9, ls=(0, (4, 2)))
    ax.text(7.7, .95, "rule in force", va="center", transform=ax.get_xaxis_transform(), fontsize=8)
    tk = list(range(0, 20, 2)); d0 = dt.date(2021, 1, 11); lab = [d0 + dt.timedelta(7 * k) for k in tk]
    ax.set_xticks(tk, [f"{x.day} {x:%b}" for x in lab]); ax.set(xlabel="Week starting (2021)", xlim=(-.7, 19.7))
    return fig


FIGS = {"fig1_lenders": lenders, "fig2_same_borrower": lender_part, "fig3_rule": rule}
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results"); ap.add_argument("--out", default="figures")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); plt.rcParams.update(RC)
    for k, fn in FIGS.items():
        fig = fn(lambda f: os.path.join(a.results, f)); fig.savefig(os.path.join(a.out, k + ".png")); plt.close(fig)
    print("wrote", sorted(FIGS))
