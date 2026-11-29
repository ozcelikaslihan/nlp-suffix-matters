"""Temperature figure: (left) corpus metrics, (right) consistency between seeds."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"BLEU": "#2a6fdb", "chrF": "#e07b00", "METEOR": "#2f9e44", "BERTScore_F1": "#9c36b5"}


def plot_temperature(corpus, cons, path, title):
    metric_cols = [c for c in COLORS if c in corpus]
    agg = corpus.groupby("temperature")[metric_cols].agg(["mean", "min", "max"])
    temps = agg.index.values
    fig, axes = plt.subplots(1, 2 if len(cons) else 1, figsize=(10, 4.2), dpi=150,
                             gridspec_kw={"width_ratios": [3, 2]} if len(cons) else None)
    ax = axes[0] if len(cons) else axes
    for m in metric_cols:
        mean, lo, hi = agg[(m, "mean")], agg[(m, "min")], agg[(m, "max")]
        ax.plot(temps, mean, marker="o", lw=2, color=COLORS[m], label=m)
        ax.fill_between(temps, lo, hi, color=COLORS[m], alpha=0.15)
        for x, y in zip(temps, mean):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=8, color=COLORS[m])
    ax.set(xticks=temps, xlabel="temperature", ylabel="corpus score (0-100)",
           title="Quality (mean of seeds, band = min–max)")
    ax.legend(frameon=False, ncol=len(metric_cols), loc="upper center", bbox_to_anchor=(0.5, -0.2))
    if len(cons):
        c = cons.groupby("temperature")[["identical_outputs_%", "BLEU_between_seeds"]].mean()
        ax2 = axes[1]
        ax2.plot(c.index, c["identical_outputs_%"], marker="s", lw=2, color="#495057",
                 label="identical outputs (%)")
        ax2.plot(c.index, c["BLEU_between_seeds"], marker="^", lw=2, color="#c92a2a",
                 ls="--", label="BLEU between seeds")
        for x, y in zip(c.index, c["identical_outputs_%"]):
            ax2.annotate(f"{y:.0f}%", (x, y), textcoords="offset points", xytext=(0, 7),
                         ha="center", fontsize=8)
        ax2.set(xticks=c.index, ylim=(0, 100), xlabel="temperature",
                title="Determinism (same sentence, different seeds)")
        ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    for a in fig.axes:
        a.grid(alpha=0.3)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
