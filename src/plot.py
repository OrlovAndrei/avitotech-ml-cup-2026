"""Plot loss and NDCG from history.json; mark the selected checkpoint."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAIN_COLOR = "#1f77b4"
VAL_COLOR = "#d62728"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="runs/history_cross")
    args = ap.parse_args()
    run = Path(args.run)
    payload = json.loads((run / "history.json").read_text(encoding="utf-8"))
    history = payload["history"]
    plots = run / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]

    def series(key):
        return [row.get(key) for row in history]

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(epochs, series("train_loss"), "o-", color=TRAIN_COLOR, label="train (epoch mean)")
    ax.plot(epochs, series("val_loss"), "s-", color=VAL_COLOR, label="val")
    tau = payload.get("config", {}).get("tau", 0.7)
    ax.set_xlabel("epoch")
    ax.set_ylabel(f"ListNet loss (tau={tau:g})")
    ax.set_title("Loss: train vs val")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(plots / "loss.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot(epochs, series("train_ndcg30"), "o-", color=TRAIN_COLOR, lw=2, label="train NDCG@30")
    ax.plot(epochs, series("val_ndcg30"), "s-", color=VAL_COLOR, lw=2, label="val NDCG@30")
    ax.plot(epochs, series("val_ndcg"), "s--", color=VAL_COLOR, lw=1.2, alpha=0.6, label="val full NDCG")
    best = payload["best_val_ndcg"]
    best_epoch = payload["best_epoch"]
    ax.axhline(best, color=VAL_COLOR, lw=0.8, ls="-.", alpha=0.5)
    ax.annotate(f"best full NDCG = {best:.4f} (epoch {best_epoch})", (best_epoch, best),
                textcoords="offset points", xytext=(4, 5), fontsize=8, color=VAL_COLOR)
    ax.set_xlabel("epoch")
    ax.set_ylabel("NDCG")
    ax.set_title("NDCG: train vs val")
    ax.grid(alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(epochs, series("val_hit30"), "s:", color="#2ca02c", lw=1.2, alpha=0.7,
             label="val: share of feeds with a positive in top-30")
    ax2.set_ylabel("hit@30", color="#2ca02c")
    ax2.tick_params(axis="y", colors="#2ca02c")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2,
              fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(plots / "ndcg.png", dpi=150)
    plt.close(fig)

    keys = list(dict.fromkeys(key for row in history for key in row))
    with open(run / "metrics.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)
    print(f"saved: {plots / 'loss.png'}\nsaved: {plots / 'ndcg.png'}\nsaved: {run / 'metrics.csv'}")


if __name__ == "__main__":
    main()
