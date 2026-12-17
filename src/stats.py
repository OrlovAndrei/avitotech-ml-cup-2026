"""Past-only item, category, user statistics and category co-visitation."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

ALPHA_ITEM = 20.0
ALPHA_CAT = 300.0
BASE_RATE = 0.022


def scan_snapshot(files, before_ts):
    return pl.scan_parquet(files).filter(pl.col("timestamp") < before_ts)


def item_stats(files, out_path, before_ts):
    frame = (
        scan_snapshot(files, before_ts)
        .select("item_id", "target", "pos", "timestamp")
        .explode(["item_id", "target", "pos"])
        .group_by("item_id")
        .agg(
            pl.len().alias("n"),
            pl.col("target").sum().alias("pos"),
            pl.col("timestamp").max().alias("last_ts"),
        )
        .collect(engine="streaming")
        .sort("item_id")
    )
    np.savez(
        out_path,
        item_id=frame["item_id"].to_numpy().astype(np.int64),
        n=frame["n"].to_numpy().astype(np.float32),
        last_ts=frame["last_ts"].to_numpy().astype(np.int64),
    )
    return len(frame)


def cat_stats(files, out_path, before_ts):
    frame = (
        scan_snapshot(files, before_ts)
        .select("category_id", "target", "pos")
        .explode(["category_id", "target", "pos"])
        .group_by("category_id")
        .agg(
            pl.len().alias("n"),
            pl.col("target").sum().alias("pos"),
            (pl.col("pos") < 30).sum().alias("n_top"),
            ((pl.col("pos") < 30) & (pl.col("target") == 1)).sum().alias("pos_top"),
        )
        .collect(engine="streaming")
        .sort("category_id")
    )
    np.savez(
        out_path,
        category_id=frame["category_id"].to_numpy().astype(np.int64),
        n=frame["n"].to_numpy().astype(np.float32),
        pos=frame["pos"].to_numpy().astype(np.float32),
        n_top=frame["n_top"].to_numpy().astype(np.float32),
        pos_top=frame["pos_top"].to_numpy().astype(np.float32),
    )
    return len(frame)


def user_stats(files, out_path, before_ts):
    frame = (
        scan_snapshot(files, before_ts)
        .select("user_id", "target", "feed_id")
        .explode("target")
        .group_by("user_id")
        .agg(
            pl.len().alias("n"),
            pl.col("target").sum().alias("pos"),
            pl.col("feed_id").n_unique().alias("feeds"),
        )
        .collect(engine="streaming")
        .sort("user_id")
    )
    np.savez(
        out_path,
        user_id=frame["user_id"].to_numpy().astype(np.int64),
        n=frame["n"].to_numpy().astype(np.float32),
        pos=frame["pos"].to_numpy().astype(np.float32),
        feeds=frame["feeds"].to_numpy().astype(np.float32),
    )
    return len(frame)


def covisit(files, out_path, limit, before_ts):
    """Weight of candidate categories seen after a user's history category."""
    matrix = np.zeros((64, 64), np.float64)
    denominator = np.zeros(64, np.float64)
    for path in files[:limit]:
        table = scan_snapshot([path], before_ts).select("category_id", "history__category_id").collect()
        for candidate, history in zip(table["category_id"].to_list(), table["history__category_id"].to_list()):
            if not history:
                continue
            counts = np.bincount(np.asarray(candidate, np.int64), minlength=64).astype(np.float64)
            for category in np.unique(np.asarray(history, np.int64)):
                matrix[category] += counts
                denominator[category] += counts.sum()
    np.save(out_path, np.divide(matrix, np.maximum(denominator[:, None], 1.0)).astype(np.float32))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/competition")
    ap.add_argument("--out", default="prep_full/stats")
    ap.add_argument("--past-frac", type=float, default=0.20,
                    help="share of the train timestamp range used for frozen statistics")
    ap.add_argument("--covisit-files", type=int, default=150)
    args = ap.parse_args()
    if not 0 < args.past_frac < 1:
        ap.error("--past-frac must be between 0 and 1")

    files = sorted((Path(args.data) / "train/impressions").glob("*.parquet"))
    if not files:
        ap.error(f"no train parquet files in {args.data}/train/impressions")
    lo, hi = pl.scan_parquet(files).select(pl.col("timestamp").min().alias("lo"),
                                           pl.col("timestamp").max().alias("hi")).collect().row(0)
    # The boundary is strict: rows with timestamp >= before_ts are not in the snapshot.
    before_ts = lo + max(1, int((hi - lo) * args.past_frac))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"frozen stats: timestamp < {before_ts} ({len(files)} train files)", flush=True)

    n_items = item_stats(files, out / "items.npz", before_ts)
    cat_stats(files, out / "cats.npz", before_ts)
    user_stats(files, out / "users.npz", before_ts)
    covisit(files, out / "covisit.npy", min(len(files), args.covisit_files), before_ts)
    (out / "stats.json").write_text(json.dumps({
        "alpha_item": ALPHA_ITEM, "alpha_cat": ALPHA_CAT, "base_rate": BASE_RATE,
        "files": len(files), "before_ts": before_ts,
        "covisit_files": min(len(files), args.covisit_files),
    }, indent=2), encoding="utf-8")
    print(f"stats ready: items={n_items} -> {out}", flush=True)


if __name__ == "__main__":
    main()
