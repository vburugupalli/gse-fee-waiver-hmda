"""Figures: binned outcomes around the cutoff, densities, year-by-year estimates and placebo cutoffs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hmda_gse import binned, density_bins, tri_w

PRE_C, POST_C = "#4C72B0", "#C44E52"


def _fit_line(ax, b, side, color, h):
    s = b[(b.bin <= 0) if side == "L" else (b.bin > 0)]
    if len(s) < 3:
        return
    w = tri_w(s.bin, h) * s["count"]
    coef = np.polyfit(s.bin, s["mean"], 1, w=np.sqrt(w))
    xs = np.linspace(s.bin.min(), s.bin.max(), 20)
    ax.plot(xs, np.polyval(coef, xs), color=color, lw=1.6)


def rd_plot(df, y, title, ylabel, path, xcol="X", h=0.20, width=0.01, cutoff_label="cutoff"):
    """Binned means and local linear fits on each side, pre vs post panels."""
    b = binned(df, y, xcol, h, width)
    b = b[b.period.isin(["pre", "post"])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, per, col, lab in zip(axes, ["pre", "post"], [PRE_C, POST_C],
                                 ["Pre-policy (2019-2021)", "Post-policy (2023-2025)"]):
        s = b[b.period == per]
        ax.scatter(s.bin, s["mean"], s=14, color=col, alpha=.85)
        _fit_line(ax, s, "L", col, h)
        _fit_line(ax, s, "R", col, h)
        ax.axvline(0, color="grey", ls="--", lw=1)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel(f"Income / AMI minus {cutoff_label}")
        ax.grid(alpha=.25)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


GROUP_C = ["#2a78d6", "#eb6834"]   # group 1, group 0


def group_rd_plot(df, y, group, labels, title, ylabel, path, xcol="X", h=0.20, width=0.01):
    """Binned means and local linear fits by group (e.g. FTHB vs repeat), pre vs post panels.
    y is first demeaned within AMI area x year so that years with different rate levels line up."""
    d = df.loc[(df[xcol].abs() <= h) & df[y].notna() & df[group].notna(),
               [xcol, y, group, "ami_area", "activity_year", "period"]].copy()
    d[y] = d[y] - d.groupby(["ami_area", "activity_year"], observed=True)[y].transform("mean")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, per, lab in zip(axes, ["pre", "post"], ["Pre-policy (2019-2021)", "Post-policy (2023-2025)"]):
        for (gv, glab), col in zip(labels.items(), GROUP_C):
            s = d[(d.period.astype(str) == per) & (d[group] == gv)]
            b = binned(s, y, xcol, h, width)
            ax.scatter(b.bin, b["mean"], s=14, color=col, alpha=.85, label=glab)
            _fit_line(ax, b, "L", col, h)
            _fit_line(ax, b, "R", col, h)
        ax.axvline(0, color="grey", ls="--", lw=1)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("Income / AMI minus cutoff")
        ax.grid(alpha=.25)
    axes[0].set_ylabel(ylabel)
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def density_plot(df, title, path, xcol="X", h=0.20, width=0.005):
    b = density_bins(df, xcol, h, width)
    b = b[b.period.isin(["pre", "post"])]
    g = b.groupby(["period", "bin"]).n.sum().reset_index()
    g["share"] = g.n / g.groupby("period").n.transform("sum")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for per, col, lab in [("pre", PRE_C, "2019-2021"), ("post", POST_C, "2023-2025")]:
        s = g[g.period == per]
        ax.plot(s.bin, s.share * 100, marker="o", ms=2.5, lw=1, color=col, label=lab)
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.set_xlabel("Income / AMI minus cutoff")
    ax.set_ylabel(f"% of applications per {width:g} bin")
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def placebo_plot(tab, title, ylabel, path):
    """Diff-in-disc estimates with 95% CIs at placebo cutoffs; the true cutoff highlighted."""
    fake, true = tab[~tab.is_true], tab[tab.is_true]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.errorbar(fake.cutoff, fake.tau, yerr=1.96 * fake.tau_se, fmt="o", ms=4, color="#8C8C8C",
                ecolor="#C8C8C8", elinewidth=1.2, capsize=0, label="Placebo cutoffs")
    ax.errorbar(true.cutoff, true.tau, yerr=1.96 * true.tau_se, fmt="D", ms=7, color=POST_C,
                elinewidth=1.8, capsize=0, label="True cutoff (100% AMI)")
    r = true.iloc[0]
    ax.annotate(f"true cutoff: {r.tau:,.0f}", (r.cutoff, r.tau), xytext=(8, 0),
                textcoords="offset points", ha="left", va="center", fontsize=8, color="#333")
    ax.axhline(0, color="grey", lw=1)
    ax.set_xlabel("Cutoff (income / AMI)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def yearly_plot(tab, title, ylabel, path):
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.errorbar(tab.year, tab.jump, yerr=1.96 * tab.se, fmt="o", color="#333", capsize=3)
    ax.axhline(0, color="grey", lw=1)
    ax.axvspan(2022.5, tab.year.max() + 0.5, color=POST_C, alpha=.08, label="post-policy")
    ax.axvline(2022, color="orange", ls=":", lw=1.2, label="2022 (partial)")
    ax.set_xticks(tab.year)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def yearly_groups_plot(tab, group, title, ylabel, path):
    """Year-by-year estimates with 95% CIs for two groups, side by side (tab: year in `period`)."""
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    groups = list(dict.fromkeys(tab[group]))
    for i, (g, col) in enumerate(zip(groups, GROUP_C)):
        s = tab[tab[group] == g]
        x = s.period.astype(int) + (i - (len(groups) - 1) / 2) * 0.18
        ax.errorbar(x, s.tau, yerr=1.96 * s.tau_se, fmt="o", ms=5, color=col, capsize=0, elinewidth=1.4, label=g)
    yrs = sorted(tab.period.astype(int).unique())
    ax.axhline(0, color="grey", lw=1)
    ax.axvspan(2022.5, max(yrs) + 0.5, color=POST_C, alpha=.06, label="post-policy")
    ax.set_xticks(yrs)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
