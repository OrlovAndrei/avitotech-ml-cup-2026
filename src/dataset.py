"""Readers for the raw parquet feeds and batching helpers."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq


def _flat(column, dtype):
    return np.asarray(column.combine_chunks().flatten(), dtype=dtype)


def gather_rows(matrix, indices, threads=8):
    """Read embedding rows from a memmap with several threads."""
    indices = np.asarray(indices, dtype=np.int64)
    out = np.empty((len(indices), matrix.shape[1]), np.int8)
    if len(indices) == 0:
        return out
    safe = np.maximum(indices, 0)
    if threads <= 1 or len(indices) < 1024:
        out[:] = matrix[safe]
        return out
    step = (len(indices) + threads - 1) // threads

    def work(start, stop):
        out[start:stop] = matrix[safe[start:stop]]

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(lambda row: work(*row),
                      [(i, min(i + step, len(indices))) for i in range(0, len(indices), step)]))
    return out


def _history_values(column, dtype):
    """Entire history: newest-first list, with no truncation."""
    values = column.combine_chunks()
    return np.asarray(values.flatten(), dtype=dtype), np.asarray(pc.list_value_length(values), np.int64)


def chunk_batches(ids, lengths, batch_size, rng, pools=50):
    """Mix batches, sorting by length inside a chunk to reduce padding."""
    permutation = rng.permutation(len(ids))
    batches = []
    span = batch_size * pools
    for i in range(0, len(permutation), span):
        part = permutation[i:i + span]
        part = part[np.argsort(lengths[part], kind="stable")]
        for j in range(0, len(part), batch_size):
            batches.append(part[j:j + batch_size])
    rng.shuffle(batches)
    return batches


class FeedData:
    """Flattened parquet rows plus the item embedding table of one split."""

    def __init__(self, split_dir, max_feeds=0, files=None, keep_ids=False):
        split_dir = Path(split_dir)
        files = sorted(files) if files else sorted((split_dir / "impressions").glob("*.parquet"))
        has_target = split_dir.name != "test"
        meta = json.loads((split_dir / "item_embeddings" / "data.meta").read_text())
        self.emb = np.memmap(split_dir / "item_embeddings" / "data.memmap", dtype=meta["dtype"],
                             mode="r", shape=tuple(meta["shape"]), order=meta["order"])

        columns = ["user_embedding", "category_id", "f1", "f2", "f3", "f4", "f5",
                   "item_id__embedding_idx", "history__item_id__embedding_idx",
                   "history__category_id", "history__event_type", "history__event_source"]
        if has_target:
            columns.append("target")
        if keep_ids:
            columns += ["feed_id", "item_id"]

        keys = ["f", "cat", "idx", "tgt", "clen", "hlen", "h_idx", "h_cat", "h_type", "h_src", "user"]
        if keep_ids:
            keys += ["feed_id", "item_id"]
        acc = {key: [] for key in keys}
        left = max_feeds
        for path in files:
            if max_feeds and left <= 0:
                break
            table = pq.read_table(path, columns=columns)
            if max_feeds and table.num_rows > left:
                table = table.slice(0, left)
            n = table.num_rows
            if max_feeds:
                left -= n
            candidate_len = np.asarray(pc.list_value_length(table["item_id__embedding_idx"].combine_chunks()))
            acc["clen"].append(candidate_len)
            acc["user"].append(_flat(table["user_embedding"], np.int8))
            acc["f"].append(np.stack([_flat(table[c], np.float32) for c in ["f1", "f2", "f3", "f4", "f5"]], 1))
            acc["cat"].append(_flat(table["category_id"], np.int64))
            acc["idx"].append(_flat(table["item_id__embedding_idx"], np.int32))
            acc["tgt"].append(_flat(table["target"], np.int8) if has_target
                              else np.zeros(int(candidate_len.sum()), np.int8))
            if keep_ids:
                acc["feed_id"].append(np.asarray(table["feed_id"].combine_chunks(), np.int32))
                acc["item_id"].append(_flat(table["item_id"], np.int32))
            for name, column, dtype in [("h_idx", "history__item_id__embedding_idx", np.int32),
                                        ("h_cat", "history__category_id", np.int64),
                                        ("h_type", "history__event_type", np.int64),
                                        ("h_src", "history__event_source", np.int64)]:
                values, history_len = _history_values(table[column], dtype)
                acc[name].append(values)
            acc["hlen"].append(history_len)

        self.user = np.concatenate(acc["user"]).reshape(-1, 128)
        self.f = np.concatenate(acc["f"])
        self.cat = np.concatenate(acc["cat"])
        self.idx = np.concatenate(acc["idx"])
        self.target = np.concatenate(acc["tgt"])
        self.hlen = np.concatenate(acc["hlen"])
        self.h_idx = np.concatenate(acc["h_idx"]) if acc["h_idx"] else np.zeros(0, np.int32)
        self.h_cat = np.concatenate(acc["h_cat"]) if acc["h_cat"] else np.zeros(0, np.int64)
        self.h_type = np.concatenate(acc["h_type"]) if acc["h_type"] else np.zeros(0, np.int64)
        self.h_src = np.concatenate(acc["h_src"]) if acc["h_src"] else np.zeros(0, np.int64)
        candidate_len = np.concatenate(acc["clen"])
        self.offsets = np.r_[0, np.cumsum(candidate_len)]
        self.h_offsets = np.r_[0, np.cumsum(self.hlen)]
        self.feed_id = np.concatenate(acc["feed_id"]) if keep_ids else None
        self.item_id = np.concatenate(acc["item_id"]) if keep_ids else None
        assert len(self.user) == len(candidate_len) == len(self.hlen)


def load_test_ids(split_dir):
    """Read only feed/item IDs and candidate offsets, without the history arrays."""
    files = sorted((Path(split_dir) / "impressions").glob("*.parquet"))
    candidate_len, feed_id, item_id = [], [], []
    for path in files:
        table = pq.read_table(path, columns=["feed_id", "item_id", "item_id__embedding_idx"])
        candidate_len.append(np.asarray(pc.list_value_length(table["item_id__embedding_idx"].combine_chunks())))
        feed_id.append(np.asarray(table["feed_id"].combine_chunks(), np.int32))
        item_id.append(np.asarray(table["item_id"].combine_chunks().flatten(), np.int32))
    offsets = np.r_[0, np.cumsum(np.concatenate(candidate_len))].astype(np.int64)
    return offsets, np.concatenate(feed_id), np.concatenate(item_id)
