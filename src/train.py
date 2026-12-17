"""Train the full-list ranker with ListNet; save the best epoch by full val NDCG."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from dataset import chunk_batches, gather_rows
from model import HistoryCrossRanker, listnet

N_MATCH = 11
BASE_RATE = 0.022


class CachedSplit:
    """Full-list candidates and complete history from a prep.py cache."""

    def __init__(self, split_dir, prep_dir, emb_in_ram=False):
        split_dir, prep_dir = Path(split_dir), Path(prep_dir)
        pmeta = json.loads((prep_dir / "meta.json").read_text(encoding="utf-8"))
        self.candidate_mode = pmeta.get("candidate_mode")
        self.stats_before_ts = pmeta.get("stats_before_ts")
        self.hist_len = pmeta.get("hist_len")
        if self.candidate_mode != "full" or self.stats_before_ts is None or self.hist_len != 0:
            raise ValueError(f"{prep_dir} is not an untruncated full-list cache; rebuild it with prep.py")
        meta = json.loads((split_dir / "item_embeddings" / "data.meta").read_text(encoding="utf-8"))
        emb_path = split_dir / "item_embeddings" / "data.memmap"
        if emb_in_ram:
            self.emb = np.fromfile(emb_path, dtype=meta["dtype"]).reshape(tuple(meta["shape"]))
        else:
            self.emb = np.memmap(emb_path, dtype=meta["dtype"], mode="r",
                                 shape=tuple(meta["shape"]), order=meta["order"])

        def load(name, dtype, shape):
            if not shape[0]:
                return np.empty(shape, dtype)
            return np.array(np.memmap(prep_dir / name, dtype, "r", shape=shape))

        n = pmeta["candidates"]
        h = pmeta["history_events"]
        # f1..f5 are quantized bins (<= 64 levels); uint8 stores them losslessly.
        raw = np.asarray(np.memmap(prep_dir / "f16.memmap", np.float16, "r", shape=(n, 5)), np.float32)
        self.f = np.rint(np.clip(raw, 0, 1) * 255).astype(np.uint8)
        del raw
        self.cat = load("cat.i8", np.int8, (n,))
        self.idx = load("idx.i32", np.int32, (n,))
        self.tgt = load("tgt.i8", np.int8, (n,))
        self.cosine = np.memmap(prep_dir / "cosine.f32", np.float32, "r", shape=(n,))
        self.h_idx = load("h_idx.i32", np.int32, (h,))
        self.h_cat = load("h_cat.i8", np.int8, (h,))
        self.h_type = load("h_type.i8", np.int8, (h,))
        self.h_src = load("h_src.i8", np.int8, (h,))
        self.offsets = np.load(prep_dir / "offsets.i64.npy")
        self.cand_lens = np.diff(self.offsets)
        self.user = np.load(prep_dir / "user.i8.npy")
        self.user_feats = np.load(prep_dir / "user_feats.f32.npy")
        self.feat = load("feat.f16", np.float16, (n, 5))
        self.feed_ok = np.load(prep_dir / "feed_ok.npy")
        self.covisit = np.load(prep_dir / "covisit.npy")
        self.h_offsets = np.load(prep_dir / "h_offsets.i64.npy")
        self.hlen = np.diff(self.h_offsets)
        self.n_feeds = pmeta["feeds"]

    def _emb(self, indices):
        vectors = gather_rows(self.emb, indices).astype(np.float32)
        missing = np.asarray(indices) < 0
        vectors[missing] = 0
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-6)
        return vectors, missing

    def batch(self, ids):
        ids = np.asarray(ids, dtype=np.int64)
        batch_size = len(ids)
        starts = self.offsets[ids]
        candidate_len = self.cand_lens[ids]
        max_candidates = int(candidate_len.max())
        history_len = self.hlen[ids].astype(np.int64)
        max_history = max(int(history_len.max()), 1)

        candidate_indices = np.concatenate([np.arange(s, s + n, dtype=np.int64)
                                            for s, n in zip(starts, candidate_len)])
        f = np.asarray(self.f[candidate_indices], np.float32) / 255.0
        cosine = self.cosine[candidate_indices]
        category = np.asarray(self.cat[candidate_indices], np.int64)
        target = np.asarray(self.tgt[candidate_indices], np.float32)
        embedding, missing = self._emb(np.asarray(self.idx[candidate_indices], np.int64))

        history_starts = self.h_offsets[ids]
        history_indices = (np.concatenate([self.h_idx[s:s + n] for s, n in zip(history_starts, history_len)])
                           if history_len.sum() else np.zeros(0, np.int64))
        history_embedding, history_missing = self._emb(history_indices.astype(np.int64))

        user = self.user[ids].astype(np.float32)
        user /= np.maximum(np.linalg.norm(user, axis=1, keepdims=True), 1e-6)
        user_features = np.asarray(self.user_feats[ids], np.float32).copy()
        user_features[:, 0] = (user_features[:, 0] - BASE_RATE) * 50.0
        user_features[:, 1] = user_features[:, 1] / 3.0
        user = np.concatenate([user, user_features], axis=1)

        static = np.asarray(self.feat[candidate_indices], np.float32).copy()
        static[:, 0] = static[:, 0] / 3.0             # item_impr = log1p(impressions)
        static[:, 2] = np.log1p(static[:, 2]) / 5.0   # item_days
        static[:, 3] = (static[:, 3] - BASE_RATE) * 50.0
        static[:, 4] = (static[:, 4] - BASE_RATE) * 50.0

        def relative_rank(values):
            _, inverse, counts = np.unique(-values, return_inverse=True, return_counts=True)
            middle = np.cumsum(counts) - (counts + 1) / 2
            return middle[inverse] / max(len(values) - 1, 1)

        out = {
            "cand_lens": candidate_len,
            "hist_lens": history_len,
            "user": user,
            "cf": np.zeros((batch_size, max_candidates, HistoryCrossRanker.N_CAND), np.float32),
            "cc": np.zeros((batch_size, max_candidates), np.int64),
            "cmask": np.ones((batch_size, max_candidates), bool),
            "tgt": np.zeros((batch_size, max_candidates), np.float32),
            "hi": np.zeros((batch_size, max_history, 128), np.float32),
            "ht": np.zeros((batch_size, max_history), np.int64),
            "hs": np.zeros((batch_size, max_history), np.int64),
            "hc": np.zeros((batch_size, max_history), np.int64),
            "hp": np.zeros((batch_size, max_history), np.int64),
            "hm": np.zeros((batch_size, max_history), np.float32),
            "hmask": np.ones((batch_size, max_history), bool),
        }
        candidate_pos = history_pos = 0
        for row, (n, h) in enumerate(zip(candidate_len, history_len)):
            ff = f[candidate_pos:candidate_pos + n]
            rank = np.stack([relative_rank(column) for column in ff.T], axis=1)
            mean = ff.mean(0, keepdims=True)
            std = np.maximum(ff.std(0, keepdims=True), 1e-6)
            z = np.clip((ff - mean) / std, -3, 3) / 3.0
            categories = category[candidate_pos:candidate_pos + n]
            share = np.bincount(categories)[categories] / n
            context = np.concatenate([rank, z, np.full((n, 1), n / 300.0, np.float32),
                                      share[:, None]], axis=1)
            candidate_embedding = embedding[candidate_pos:candidate_pos + n]
            centroid = candidate_embedding.mean(0)
            centroid /= max(float(np.linalg.norm(centroid)), 1e-6)
            cos_centroid = candidate_embedding @ centroid

            if h:
                similarity = candidate_embedding @ history_embedding[history_pos:history_pos + h].T
                history_categories = self.h_cat[history_starts[row]:history_starts[row] + h]
                presence = np.zeros(54, bool)
                presence[history_categories] = True
                counts = np.bincount(history_categories, minlength=54)[categories].astype(np.float32)
                unique_categories, first_index = np.unique(history_categories, return_index=True)
                first = np.full(54, -1, np.int64)
                first[unique_categories] = first_index
                first_for_candidate = first[categories]
                decay = 0.97 ** np.arange(h)
                match = np.stack([
                    similarity.max(1),
                    np.sort(similarity, axis=1)[:, -min(3, h):].mean(1),
                    similarity.mean(1),
                    similarity[:, 0],
                    similarity[:, :min(10, h)].mean(1),
                    (similarity * decay).sum(1) / decay.sum(),
                    similarity.std(1),
                    presence[categories].astype(np.float32),
                    counts / h,
                    np.where(first_for_candidate >= 0,
                             1.0 / (1.0 + np.maximum(first_for_candidate, 0)), 0.0).astype(np.float32),
                    np.full(n, h / 64.0, np.float32),
                ], axis=1)
                out["hi"][row, :h] = history_embedding[history_pos:history_pos + h]
                out["ht"][row, :h] = self.h_type[history_starts[row]:history_starts[row] + h]
                out["hs"][row, :h] = self.h_src[history_starts[row]:history_starts[row] + h]
                out["hc"][row, :h] = history_categories
                out["hp"][row, :h] = np.arange(h)
                out["hm"][row, :h] = history_missing[history_pos:history_pos + h]
                out["hmask"][row, :h] = False
                history_pos += h

                max_similarity = similarity.max(1)
                cos_rank = relative_rank(max_similarity)
                cos_dev = max_similarity - max_similarity.mean()
                history_categories = self.h_cat[
                    history_starts[row]:history_starts[row] + h].astype(np.int64)
                weight = 0.97 ** np.arange(h)
                covisit = (self.covisit[history_categories][:, categories] * weight[:, None]).sum(0) / weight.sum()
                extra = np.stack([cos_rank, cos_dev, cos_centroid, covisit], axis=1).astype(np.float32)
            else:
                match = np.zeros((n, N_MATCH), np.float32)
                extra = np.zeros((n, 4), np.float32)
                extra[:, 2] = cos_centroid
                out["hmask"][row, 0] = False

            out["cf"][row, :n, 0:5] = ff
            out["cf"][row, :n, 5:17] = context
            out["cf"][row, :n, 17:145] = candidate_embedding
            out["cf"][row, :n, 145] = missing[candidate_pos:candidate_pos + n]
            out["cf"][row, :n, 146:157] = match
            out["cf"][row, :n, 157:162] = static[candidate_pos:candidate_pos + n]
            out["cf"][row, :n, 162:166] = extra
            out["cf"][row, :n, 166] = cosine[candidate_pos:candidate_pos + n]
            out["cc"][row, :n] = categories
            out["tgt"][row, :n] = target[candidate_pos:candidate_pos + n]
            out["cmask"][row, :n] = False
            candidate_pos += n
        return out


@torch.no_grad()
def evaluate(model, data, ids, device, batch_size=16, tau=0.7):
    """Measure full NDCG, NDCG@30 and ListNet on complete feeds."""
    model.eval()
    ids = np.asarray(ids)
    ids = ids[np.argsort(data.cand_lens[ids], kind="stable")]
    n30, nfull, hit, cosine30 = [], [], [], []
    loss_sum, loss_count = 0.0, 0
    for i in range(0, len(ids), batch_size):
        chunk = np.asarray(ids[i:i + batch_size])
        batch = data.batch(chunk)
        logits = model(batch, device).float()
        rows = logits.cpu().numpy()
        invalid = np.any(~np.isfinite(rows) & ~batch["cmask"], axis=1)
        if invalid.any():
            raise FloatingPointError(f"non-finite evaluation logits; feed indices={chunk[invalid].tolist()}")
        mask = torch.from_numpy(batch["cmask"]).to(device)
        target = torch.from_numpy(batch["tgt"]).to(device)
        valid = (batch["tgt"] > 0).any(axis=1)
        n_valid = int(valid.sum())
        if n_valid:
            valid_mask = torch.from_numpy(valid).to(device)
            value = float(listnet(logits[valid_mask], target[valid_mask], mask[valid_mask], tau=tau))
            if not math.isfinite(value):
                raise FloatingPointError(f"non-finite evaluation loss; feed indices={chunk.tolist()}")
            loss_sum += value * n_valid
            loss_count += n_valid
        for row, n in enumerate(batch["cand_lens"]):
            target_row = batch["tgt"][row, :n]
            cosine = batch["cf"][row, :n, -1]
            order = np.argsort(-rows[row, :n], kind="stable")
            ranked = target_row[order]
            ideal = np.sort(target_row)[::-1]
            discount = 1.0 / np.log2(np.arange(len(order)) + 2)
            for cap, accumulator in ((30, n30), (len(order), nfull)):
                denominator = float(np.dot(ideal[:cap], discount[:cap]))
                accumulator.append(float(np.dot(ranked[:cap], discount[:cap])) / denominator
                                   if denominator else 1.0)
            d30 = float(np.dot(ideal[:30], discount[:30]))
            cosine_order = np.argsort(-cosine, kind="stable")[:30]
            cosine30.append(float(np.dot(target_row[cosine_order], discount[:30])) / d30 if d30 else 1.0)
            hit.append(float(ranked[:30].sum() > 0))
    model.train()
    return {"ndcg30": float(np.mean(n30)), "ndcg": float(np.mean(nfull)), "hit30": float(np.mean(hit)),
            "loss": loss_sum / loss_count if loss_count else None,
            "cosine_ndcg30": float(np.mean(cosine30))}


def atomic_save(obj, path):
    temporary = path.with_name(path.name + ".tmp")
    torch.save(obj, temporary)
    temporary.replace(path)


def write_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


@torch.no_grad()
def check_training_state(model, optimizer):
    values = list(model.named_parameters())
    for index, state in enumerate(optimizer.state.values()):
        values.extend((f"optimizer[{index}].{key}", value)
                      for key, value in state.items() if torch.is_tensor(value))
    groups = {}
    for name, value in values:
        groups.setdefault(value.device, []).append((name, torch.isfinite(value).all()))
    for group in groups.values():
        finite = torch.stack([ok for _, ok in group]).cpu().tolist()
        if not all(finite):
            raise FloatingPointError(f"non-finite training state: "
                                     f"{[name for (name, _), ok in zip(group, finite) if not ok]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/competition")
    ap.add_argument("--prep", default="prep_full")
    ap.add_argument("--out", default="runs/history_cross")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-batch", type=int, default=16)
    ap.add_argument("--train-eval-feeds", type=int, default=10000)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=6,
                    help="stop if full val NDCG does not improve for N epochs (0 = off)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--emb-in-ram", action="store_true", help="keep the item embedding table in RAM")
    args = ap.parse_args()
    if not (math.isfinite(args.lr) and args.lr > 0 and math.isfinite(args.tau) and args.tau > 0
            and 0 <= args.warmup_frac < 1 and 0 <= args.dropout < 1 and args.wd >= 0
            and min(args.epochs, args.batch_size, args.eval_batch, args.d, args.layers, args.heads,
                    args.hidden) > 0 and args.patience >= 0):
        ap.error("invalid training hyperparameters")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    if any((out / name).exists() for name in ("model.pt", "history.json", "config.json")):
        ap.error(f"{out} already contains a run; use a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"device={device}, torch={torch.__version__}", flush=True)

    started = time.time()
    train = CachedSplit(Path(args.data) / "train", Path(args.prep) / "train", emb_in_ram=args.emb_in_ram)
    val = CachedSplit(Path(args.data) / "val", Path(args.prep) / "val", emb_in_ram=args.emb_in_ram)
    if (train.stats_before_ts, train.hist_len) != (val.stats_before_ts, val.hist_len):
        ap.error("train and val caches must use the same frozen statistics window and history mode")
    if train.candidate_mode != "full" or train.hist_len != 0:
        ap.error("expected a full-list cache with complete history")

    params = {"arch": "history-cross", "d": args.d, "layers": args.layers, "heads": args.heads,
              "dropout": args.dropout, "hidden": args.hidden, "hist_len": 0,
              "candidate_mode": "full", "stats_before_ts": train.stats_before_ts}
    n_cat = 54
    model = HistoryCrossRanker(n_cat, args.d, args.layers, args.heads, args.dropout, args.hidden).to(device)
    n_params = sum(parameter.numel() for parameter in model.parameters())
    print(f"history-cross: d={args.d}, layers={args.layers}, params={n_params:,}, seed={args.seed}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    pool = np.flatnonzero(train.feed_ok)
    if len(pool) == 0:
        ap.error("no train feeds with a positive after the frozen statistics window")
    print(f"training on {len(pool):,} full feeds with a positive", flush=True)
    eval_ids = pool[rng.choice(len(pool), size=min(args.train_eval_feeds, len(pool)), replace=False)]
    val_ids = np.arange(val.n_feeds)
    steps_per_epoch = math.ceil(len(pool) / args.batch_size)
    pool_lengths = train.cand_lens[pool]
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * args.warmup_frac))

    def learning_rate(step):
        if step < warmup_steps:
            return args.lr * (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return args.lr * 0.5 * (1 + math.cos(math.pi * progress))

    history, best, best_epoch, step = [], -1.0, 0, 0
    check_training_state(model, optimizer)
    for epoch in range(1, args.epochs + 1):
        epoch_started = time.time()
        model.train()
        run_loss, run_feeds, ema = 0.0, 0, None
        for batch_index, batch_positions in enumerate(chunk_batches(pool, pool_lengths, args.batch_size, rng)):
            ids = pool[batch_positions]
            batch = train.batch(ids)
            lr = learning_rate(step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            logits = model(batch, device)
            target = torch.from_numpy(batch["tgt"]).to(device)
            mask = torch.from_numpy(batch["cmask"]).to(device)
            loss = listnet(logits, target, mask, tau=args.tau)
            value = float(loss.detach())
            if not math.isfinite(value):
                bad_inputs = [name for name, array in batch.items()
                              if array.dtype.kind == "f" and not np.isfinite(array).all()]
                raise FloatingPointError(
                    f"non-finite loss; epoch={epoch} batch={batch_index + 1} step={step} lr={lr:.3g}; "
                    f"feed indices={ids.tolist()}; non-finite input arrays={bad_inputs}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            try:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            except RuntimeError as exc:
                raise RuntimeError(
                    f"gradient clipping failed before optimizer.step; "
                    f"epoch={epoch} batch={batch_index + 1} step={step} lr={lr:.3g}; "
                    f"feed indices={ids.tolist()}: {exc}") from exc
            optimizer.step()
            step += 1
            run_loss += value * len(ids)
            run_feeds += len(ids)
            ema = value if ema is None else 0.98 * ema + 0.02 * value
            if (batch_index + 1) % 200 == 0:
                elapsed = time.time() - epoch_started
                print(f"  epoch {epoch} batch {batch_index + 1}/{steps_per_epoch} loss={ema:.4f} "
                      f"{elapsed:.0f}s ({(batch_index + 1) / elapsed:.1f} batch/s)", flush=True)

        train_loss = run_loss / max(run_feeds, 1)
        check_training_state(model, optimizer)
        train_metrics = evaluate(model, train, eval_ids, device, args.eval_batch, args.tau)
        val_metrics = evaluate(model, val, val_ids, device, args.eval_batch, args.tau)
        record = {
            "epoch": epoch, "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["loss"], 5) if val_metrics["loss"] is not None else None,
            "train_ndcg": round(train_metrics["ndcg"], 5),
            "train_ndcg30": round(train_metrics["ndcg30"], 5),
            "train_hit30": round(train_metrics["hit30"], 4),
            "val_ndcg": round(val_metrics["ndcg"], 5),
            "val_ndcg30": round(val_metrics["ndcg30"], 5),
            "val_hit30": round(val_metrics["hit30"], 4),
            "val_cosine_ndcg30": round(val_metrics["cosine_ndcg30"], 5),
            "lr": round(learning_rate(step), 6), "epoch_sec": round(time.time() - epoch_started, 1),
        }
        if val_metrics["ndcg"] > best:
            best = val_metrics["ndcg"]
            best_epoch = epoch
            atomic_save({"state_dict": model.state_dict(), "n_cat": n_cat, "params": params,
                         "epoch": epoch, "seed": args.seed, "best_val_ndcg": best}, out / "model.pt")
            record["saved"] = True
        history.append(record)
        write_json(out / "history.json", {
            "config": vars(args), "history": history, "params": n_params,
            "metric": "ndcg", "best_val_ndcg": best, "best_epoch": best_epoch,
        })
        print(json.dumps(record, ensure_ascii=False), flush=True)
        if args.patience and (epoch - best_epoch) >= args.patience:
            print(f"early stop: no improvement in full val NDCG for {epoch - best_epoch} epochs", flush=True)
            break
    print(f"done: best full val NDCG = {best:.5f} (epoch {best_epoch}), "
          f"total {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main()
