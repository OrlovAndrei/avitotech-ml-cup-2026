"""Build full-list caches with complete history and frozen feature statistics.

Each split writes f16.memmap, cat.i8, idx.i32, tgt.i8, cosine.f32, feat.f16,
feed_ok.npy, user.i8.npy, user_feats.f32.npy, h_*.i8/i32, offsets.i64.npy,
h_offsets.i64.npy, cand_lens.i64.npy, covisit.npy and meta.json.

All candidates are kept. item_ctr and item_ctr_top are never built as features.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from dataset import FeedData


def list_lengths(parquet_file, column):
    values = pq.read_table(parquet_file, columns=[column])[column].combine_chunks()
    return np.asarray(pc.list_value_length(values), np.int64)


def plan_files(files, max_feeds):
    plan, left = [], max_feeds if max_feeds else None
    for path in files:
        n = pq.ParquetFile(path).metadata.num_rows
        take = n if left is None else min(n, left)
        plan.append((path, take))
        if left is not None:
            left -= take
            if left <= 0:
                break
    return plan


def lookup(sorted_ids, arrays, query, default=0.0):
    position = np.searchsorted(sorted_ids, query)
    safe = np.minimum(position, len(sorted_ids) - 1)
    found = (position < len(sorted_ids)) & (sorted_ids[safe] == query)
    return {key: np.where(found, value[safe], default) for key, value in arrays.items()}, found


def load_stats(stats_dir):
    items = np.load(Path(stats_dir) / "items.npz")
    cats = np.load(Path(stats_dir) / "cats.npz")
    users = np.load(Path(stats_dir) / "users.npz")
    return {
        "item_id": items["item_id"], "item": {k: items[k] for k in ("n", "last_ts")},
        "cat_id": cats["category_id"], "cat": {k: cats[k] for k in ("n", "pos", "n_top", "pos_top")},
        "user_id": users["user_id"], "user": {k: users[k] for k in ("n", "pos", "feeds")},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/competition")
    ap.add_argument("--out", default="prep_full")
    ap.add_argument("--stats", default="prep_full/stats")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--max-feeds", type=int, default=0)
    args = ap.parse_args()

    cfg = json.loads((Path(args.stats) / "stats.json").read_text(encoding="utf-8"))
    before_ts = cfg.get("before_ts")
    if before_ts is None:
        ap.error("stats must come from a frozen timestamp window; run stats.py first")
    stats = load_stats(args.stats)
    a_item, a_cat, base = cfg["alpha_item"], cfg["alpha_cat"], cfg["base_rate"]
    print(f"full candidate lists and full history; stats timestamp < {before_ts}", flush=True)

    for split in args.splits:
        split_dir = Path(args.data) / split
        out = Path(args.out) / split
        out.mkdir(parents=True, exist_ok=True)
        plan = plan_files(sorted((split_dir / "impressions").glob("*.parquet")), args.max_feeds)
        if not plan:
            raise ValueError(f"no parquet files in {split_dir / 'impressions'}")

        candidate_len = np.concatenate([list_lengths(path, "item_id__embedding_idx")[:take]
                                        for path, take in plan])
        if (candidate_len == 0).any():
            raise ValueError(f"{split} contains an empty candidate list")
        history_len = np.concatenate([list_lengths(path, "history__item_id__embedding_idx")[:take]
                                      for path, take in plan])
        n_feeds, n_candidates, n_history = len(candidate_len), int(candidate_len.sum()), int(history_len.sum())
        print(f"[{split}] feeds={n_feeds}, candidates={n_candidates}, "
              f"history_events={n_history}, max_history={history_len.max()}", flush=True)

        emb_meta = json.loads((split_dir / "item_embeddings/data.meta").read_text(encoding="utf-8"))
        emb = np.memmap(split_dir / "item_embeddings/data.memmap", dtype=emb_meta["dtype"], mode="r",
                        shape=tuple(emb_meta["shape"]), order=emb_meta["order"])

        fmm = np.memmap(out / "f16.memmap", np.float16, "w+", shape=(n_candidates, 5))
        cmm = np.memmap(out / "cat.i8", np.int8, "w+", shape=(n_candidates,))
        imm = np.memmap(out / "idx.i32", np.int32, "w+", shape=(n_candidates,))
        tmm = np.memmap(out / "tgt.i8", np.int8, "w+", shape=(n_candidates,))
        cosine_mm = np.memmap(out / "cosine.f32", np.float32, "w+", shape=(n_candidates,))
        feature_mm = np.memmap(out / "feat.f16", np.float16, "w+", shape=(n_candidates, 5))
        user = np.zeros((n_feeds, 128), np.int8)
        user_feats = np.zeros((n_feeds, 3), np.float32)
        feed_ok = np.zeros(n_feeds, bool)
        # A split with no history still needs mappable files. The dummy row is not an event.
        h_idx = np.memmap(out / "h_idx.i32", np.int32, "w+", shape=(max(1, n_history),))
        h_cat = np.memmap(out / "h_cat.i8", np.int8, "w+", shape=(max(1, n_history),))
        h_type = np.memmap(out / "h_type.i8", np.int8, "w+", shape=(max(1, n_history),))
        h_src = np.memmap(out / "h_src.i8", np.int8, "w+", shape=(max(1, n_history),))

        cand_pos = hist_pos = feed_pos = 0
        for file_index, (path, take) in enumerate(plan):
            fd = FeedData(split_dir, max_feeds=take, files=[path], keep_ids=True)
            n_feeds_here, n_candidates_here = len(fd.offsets) - 1, len(fd.idx)

            # Raw user x item cosine is a single feature, not a ranking prior.
            item_indices = np.asarray(fd.idx, np.int64)
            item_vectors = emb[np.maximum(item_indices, 0)].astype(np.float32)
            item_vectors[item_indices < 0] = 0
            user_vectors = fd.user.astype(np.float32)[np.repeat(np.arange(n_feeds_here), np.diff(fd.offsets))]
            dot = np.einsum("ij,ij->i", item_vectors, user_vectors)
            denom = np.linalg.norm(item_vectors, axis=1) * np.linalg.norm(user_vectors, axis=1)
            cosine = np.divide(dot, denom, out=np.zeros_like(dot), where=denom > 0)

            meta = pq.read_table(path, columns=["timestamp", "user_id"])
            timestamp = np.asarray(meta["timestamp"].combine_chunks())[:n_feeds_here].astype(np.int64)
            user_id = np.asarray(meta["user_id"].combine_chunks())[:n_feeds_here].astype(np.int64)
            if split != "train" and (timestamp < before_ts).any():
                raise ValueError(f"{split} overlaps the frozen statistics window")

            candidate_item = fd.item_id.astype(np.int64)
            item_values, item_found = lookup(stats["item_id"], stats["item"], candidate_item)
            feed_ts = np.repeat(timestamp, np.diff(fd.offsets))
            days = np.where(item_found & (item_values["last_ts"] > 0),
                            np.clip((feed_ts - item_values["last_ts"]) / 86400.0, 0, 365), 0).astype(np.float32)
            cat_values, _ = lookup(stats["cat_id"], stats["cat"], fd.cat.astype(np.int64))
            features = np.stack([
                np.log1p(item_values["n"]), item_found.astype(np.float32), days,
                (cat_values["pos"] + a_cat * base) / (cat_values["n"] + a_cat),
                (cat_values["pos_top"] + a_cat * base) / (cat_values["n_top"] + a_cat),
            ], axis=1).astype(np.float16)

            user_values, user_found = lookup(stats["user_id"], stats["user"], user_id)
            user_feats[feed_pos:feed_pos + n_feeds_here, 0] = (
                (user_values["pos"] + a_item * base) / (user_values["n"] + a_item))
            user_feats[feed_pos:feed_pos + n_feeds_here, 1] = np.log1p(user_values["feeds"])
            user_feats[feed_pos:feed_pos + n_feeds_here, 2] = user_found.astype(np.float32)

            if split == "train":
                has_positive = np.logical_or.reduceat(fd.target > 0, fd.offsets[:-1])
                feed_ok[feed_pos:feed_pos + n_feeds_here] = (timestamp >= before_ts) & has_positive
            else:
                feed_ok[feed_pos:feed_pos + n_feeds_here] = True

            fmm[cand_pos:cand_pos + n_candidates_here] = fd.f.astype(np.float16)
            cmm[cand_pos:cand_pos + n_candidates_here] = fd.cat.astype(np.int8)
            imm[cand_pos:cand_pos + n_candidates_here] = fd.idx
            tmm[cand_pos:cand_pos + n_candidates_here] = fd.target.astype(np.int8)
            cosine_mm[cand_pos:cand_pos + n_candidates_here] = cosine
            feature_mm[cand_pos:cand_pos + n_candidates_here] = features
            user[feed_pos:feed_pos + n_feeds_here] = fd.user
            h_idx[hist_pos:hist_pos + len(fd.h_idx)] = fd.h_idx
            h_cat[hist_pos:hist_pos + len(fd.h_cat)] = fd.h_cat.astype(np.int8)
            h_type[hist_pos:hist_pos + len(fd.h_type)] = fd.h_type.astype(np.int8)
            h_src[hist_pos:hist_pos + len(fd.h_src)] = fd.h_src.astype(np.int8)
            cand_pos += n_candidates_here
            hist_pos += len(fd.h_idx)
            feed_pos += n_feeds_here
            if (file_index + 1) % 50 == 0:
                print(f"  [{split}] {file_index + 1}/{len(plan)} files, candidates {cand_pos}/{n_candidates}",
                      flush=True)

        assert cand_pos == n_candidates and hist_pos == n_history and feed_pos == n_feeds
        np.save(out / "offsets.i64.npy", np.r_[0, np.cumsum(candidate_len)].astype(np.int64))
        np.save(out / "feed_ok.npy", feed_ok)
        np.save(out / "user.i8.npy", user)
        np.save(out / "user_feats.f32.npy", user_feats)
        np.save(out / "h_offsets.i64.npy", np.r_[0, np.cumsum(history_len)].astype(np.int64))
        np.save(out / "cand_lens.i64.npy", candidate_len)
        shutil.copyfile(Path(args.stats) / "covisit.npy", out / "covisit.npy")
        meta_out = {"split": split, "feeds": n_feeds, "candidates": n_candidates,
                    "history_events": n_history, "hist_len": 0,
                    "candidate_mode": "full", "stats_before_ts": before_ts,
                    "trainable_feeds": int(feed_ok.sum())}
        for array in (fmm, cmm, imm, tmm, cosine_mm, feature_mm, h_idx, h_cat, h_type, h_src):
            array.flush()
        (out / "meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
        print(f"[{split}] done: {json.dumps(meta_out)}", flush=True)


if __name__ == "__main__":
    main()
