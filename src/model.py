"""Candidate-to-history cross-attention ranker and its ListNet loss."""

import torch
from torch import nn
from torch.nn import functional as F


class HistoryCrossBlock(nn.Module):
    """Candidates attend to history events; candidates never attend to each other."""

    def __init__(self, d, heads, hidden, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, hidden), nn.GELU(),
                                nn.Dropout(dropout), nn.Linear(hidden, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, history, history_mask, empty_history):
        context, _ = self.attn(self.norm(x), history, history, key_padding_mask=history_mask,
                               need_weights=False)
        x = x + self.drop(context.masked_fill(empty_history[:, None, None], 0.0))
        return x + self.drop(self.ff(x))


class HistoryCrossRanker(nn.Module):
    """Full-list ranker with direct attention to all events in the feed history."""

    N_CAND = 167          # 5 f + 12 feed context + 128 item emb + missing + 11 match + 5 stats + 4 extra + cosine
    N_USER = 131          # 128 user emb + 3 user statistics

    def __init__(self, n_cat=54, d=256, layers=6, heads=8, dropout=0.1, hidden=512):
        super().__init__()
        self.cat = nn.Embedding(n_cat, 8, padding_idx=0)
        self.cand = nn.Sequential(nn.Linear(self.N_CAND + 8, hidden), nn.GELU(),
                                  nn.LayerNorm(hidden), nn.Linear(hidden, d))
        self.user = nn.Sequential(nn.Linear(self.N_USER, d), nn.GELU())
        self.event_type = nn.Embedding(16, 8)
        self.event_source = nn.Embedding(32, 4)
        self.event_cat = nn.Embedding(n_cat, 8)
        # Continuous positional encodings do not impose a maximum history length.
        self.register_buffer("position_freq", torch.logspace(0, 1, 8), persistent=False)
        self.event = nn.Sequential(nn.Linear(128 + 8 + 4 + 8 + 16 + 1, hidden), nn.GELU(),
                                   nn.LayerNorm(hidden), nn.Linear(hidden, d), nn.LayerNorm(d))
        self.blocks = nn.ModuleList(HistoryCrossBlock(d, heads, hidden, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def encode_candidates(self, batch, device):
        t = lambda key: torch.from_numpy(batch[key]).to(device, non_blocking=True)
        x = self.cand(torch.cat([t("cf"), self.cat(t("cc"))], dim=-1))
        x = x + self.user(t("user"))[:, None, :]
        angle = torch.log1p(t("hp").float())[..., None] * self.position_freq
        history = self.event(torch.cat([
            t("hi"), self.event_type(t("ht")), self.event_source(t("hs")),
            self.event_cat(t("hc")), angle.sin(), angle.cos(), t("hm")[..., None],
        ], dim=-1))
        empty_history = t("hist_lens") == 0
        history_mask = t("hmask")
        for block in self.blocks:
            x = block(x, history, history_mask, empty_history)
        return self.norm(x)

    def forward(self, batch, device):
        return self.head(self.encode_candidates(batch, device)).squeeze(-1)


def listnet(logits, target, mask, tau=0.7):
    """Listwise cross-entropy over real candidates in each feed.

    Padded positions never enter the softmax or the target normalization. The
    calculation is in float32: metrics are not scaled by temperature, while the
    training loss uses tau=0.7.
    """
    scores = (logits.float() / tau).masked_fill(mask, -torch.inf)
    log_prob = F.log_softmax(scores, dim=1).masked_fill(mask, 0.0)
    target = target.float().masked_fill(mask, 0.0)
    target_dist = target / target.sum(dim=1, keepdim=True).clamp_min(1.0)
    return -(target_dist * log_prob).sum(dim=1).mean()


if __name__ == "__main__":
    ranker = HistoryCrossRanker()
    print(f"parameters: {sum(p.numel() for p in ranker.parameters()):,}")
