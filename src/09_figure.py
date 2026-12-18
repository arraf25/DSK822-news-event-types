import matplotlib.pyplot as plt
import pandas as pd

STYLE = {
    "analyst_up": ("Analyst upgrade", "#1b7837"),
    "analyst_down": ("Analyst downgrade", "#b2182b"),
    "analyst_other": ("Other analyst action", "#7fbf7b"),
    "earnings": ("Earnings", "#2166ac"),
    "mna": ("Mergers and acquisitions", "#e08214"),
    "legal": ("Legal or regulatory", "#762a83"),
    "other": ("Other news", "#888888"),
}
NAMES = {t: v[0] for t, v in STYLE.items()}
COLORS = {t: v[1] for t, v in STYLE.items()}


def panel_path(ax):
    path = pd.read_csv("results/event_path_by_type.csv")
    for t, g in path.groupby("type", sort=False):
        ax.plot(g["day"], g["mean"], color=COLORS[t], lw=1.8, label=NAMES[t])
        low, high = g["mean"] - 1.96 * g["se"], g["mean"] + 1.96 * g["se"]
        ax.fill_between(g["day"], low, high, color=COLORS[t], alpha=0.15, lw=0)
    ax.axhline(0, color="black", lw=0.6)
    ax.axvspan(-1, 1, color="grey", alpha=0.08, lw=0)
    ax.set_xlabel("Trading days relative to the news date (day 0)")
    ax.set_ylabel("Cumulative abnormal return (pp)")
    ax.set_xlim(-5, 10)
    ax.set_title("A. Direction of the reaction", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.33), ncol=2)


def panel_size(ax):
    es = pd.read_csv("results/event_study_by_type.csv")
    m = es[es["window"] == "main"].set_index("type").reindex(list(NAMES))
    y = range(len(m))
    ax.barh(y, m["mean_abs"], xerr=1.96 * m["se_abs"], color=[COLORS[t] for t in m.index], height=0.6)
    ax.set_yticks(list(y), [NAMES[t] for t in m.index], fontsize=8)
    ax.axvline(m.loc["other", "mean_abs"], color="black", lw=0.8, ls="--")
    ax.invert_yaxis()
    ax.set_xlabel("Mean absolute CAR, days -1 to +1 (pp)")
    ax.set_xlim(0, m["mean_abs"].max() * 1.15)
    ax.set_title("B. Size of the reaction", loc="left", fontsize=10)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), gridspec_kw={"width_ratios": [1.6, 1]})
    panel_path(axes[0])
    panel_size(axes[1])
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/figure1_car_by_type.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
