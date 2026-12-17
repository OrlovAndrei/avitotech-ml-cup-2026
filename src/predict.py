"""Rank all test candidates with raw logits and write a zstd parquet submission."""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch

from dataset import load_test_ids
from model import HistoryCrossRanker
from train import CachedSplit


def ranked_feeds(model, data, device, batch_size):
    """Yield each feed index and its candidates sorted by descending raw logit."""
    feeds = np.argsort(data.cand_lens, kind="stable")
    for i in range(0, len(feeds), batch_size):
        chunk = feeds[i:i + batch_size]
        batch = data.batch(chunk)
        with torch.inference_mode():
            scores = model(batch, device).float().cpu().numpy()
        for row, feed in enumerate(chunk):
            size = int(batch["cand_lens"][row])
            real_scores = scores[row, :size]
            if not np.isfinite(real_scores).all():
                raise FloatingPointError(f"non-finite logits on test feed {int(feed)}")
            yield int(feed), np.argsort(-real_scores, kind="stable")
        if (i // batch_size + 1) % 50 == 0:
            print(f"  {i + len(chunk)}/{len(feeds)} feeds", flush=True)


def write_submission(path, check_path, feed_ids, item_ids, scores, template):
    frame = pl.DataFrame({"feed_id": feed_ids, "item_id": item_ids, "score": scores})
    unique = int(frame.select(pl.struct("feed_id", "item_id").n_unique()).item())
    assert unique == len(frame), f"{path}: duplicate keys: {len(frame) - unique}"
    frame.write_parquet(path, compression="zstd")
    print(f"wrote {len(frame)} rows -> {path}", flush=True)

    if template is not None:
        joined = template.join(frame, on=["feed_id", "item_id"], how="left", validate="1:1")
        missing = int(joined["score"].null_count())
        report = {
            "template_rows": len(template), "submission_rows": len(frame),
            "missing_keys": missing, "duplicates": len(frame) - unique,
            "extra_keys": len(frame) - (len(template) - missing),
            "feeds": int(frame["feed_id"].n_unique()),
            "score_min": float(scores.min()), "score_max": float(scores.max()),
        }
        check_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/competition")
    ap.add_argument("--prep", default="prep_full")
    ap.add_argument("--run", default="runs/history_cross", help="directory containing model.pt")
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check-template", default="data/competition/sample_submission.parquet")
    args = ap.parse_args()
    if args.batch_size <= 0:
        ap.error("--batch-size must be positive")

    run = Path(args.run)
    checkpoint_path = run / "model.pt"
    if not checkpoint_path.is_file():
        ap.error(f"{checkpoint_path} not found")
    out_path = Path(args.out) if args.out else run / "submission.parquet"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    params = checkpoint["params"]
    if params.get("arch") != "history-cross" or params.get("candidate_mode") != "full" or params.get("hist_len") != 0:
        ap.error(f"{checkpoint_path} is not a history-cross checkpoint trained on the complete-list cache")
    model = HistoryCrossRanker(checkpoint["n_cat"], params["d"], params["layers"], params["heads"],
                               params["dropout"], params["hidden"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    print(f"{run}: epoch={checkpoint.get('epoch', '?')}, seed={checkpoint.get('seed', '?')}, "
          f"params={sum(p.numel() for p in model.parameters()):,}", flush=True)

    test = CachedSplit(Path(args.data) / "test", Path(args.prep) / "test")
    if (test.stats_before_ts, test.hist_len) != (params["stats_before_ts"], 0):
        ap.error("test cache does not match the checkpoint's frozen statistics window or history mode")
    raw_offsets, raw_feed_ids, raw_item_ids = load_test_ids(Path(args.data) / "test")
    if not np.array_equal(raw_offsets, test.offsets):
        raise SystemExit(f"prep/test does not match the data: cache feeds={test.n_feeds} "
                         f"({int(test.offsets[-1])} candidates), data feeds={len(raw_feed_ids)} "
                         f"({len(raw_item_ids)} candidates). Rebuild prep for test.")

    n_total = len(raw_item_ids)
    feed_out = np.empty(n_total, np.int32)
    item_out = np.empty(n_total, np.int32)
    score_out = np.empty(n_total, np.float32)
    for feed, order in ranked_feeds(model, test, device, args.batch_size):
        start, stop = test.offsets[feed:feed + 2]
        size = int(stop - start)
        feed_out[start:stop] = raw_feed_ids[feed]
        item_out[start:stop] = raw_item_ids[start:stop][order]
        # Submission encodes the rank inside the feed; it is not the model logit.
        score_out[start:stop] = 1.0 - np.arange(size) / size

    template = None
    if args.check_template and Path(args.check_template).is_file():
        template = pl.read_parquet(args.check_template, columns=["feed_id", "item_id"])
    elif args.check_template:
        print(f"warning: template not found: {args.check_template}; skipping template checks", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_submission(out_path, out_path.parent / "submission_check.json",
                     feed_out, item_out, score_out, template)


if __name__ == "__main__":
    main()
