"""The decoder from panel 6, small enough to train on a laptop CPU.

Same shape as the ~8B support assistant in the comic -- token embedding ->
N transformer blocks (self-attention + feed-forward) -> LM head -- just with
tiny dimensions. Scale ``d_model`` / ``n_layers`` up and nothing else changes.

Byte-level tokenizer (vocab = 256) so no tokenizer download is needed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 256  # bytes


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8", errors="replace"))


def decode(ids: list[int]) -> str:
    return bytes(i for i in ids if 0 <= i < 256).decode("utf-8", errors="replace")


class Block(nn.Module):
    """One transformer block: self-attention + feed-forward, pre-norm."""

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model)
        )

    def forward(self, x):
        t = x.size(1)
        causal = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), 1)
        h = self.ln1(x)
        x = x + self.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        return x + self.ff(self.ln2(x))


class TinyDecoder(nn.Module):
    """embed -> N x Block -> LM head (predicts the next token)."""

    def __init__(self, d_model=128, n_heads=4, n_layers=4, max_len=256):
        super().__init__()
        self.max_len = max_len
        self.embed = nn.Embedding(VOCAB_SIZE, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(Block(d_model, n_heads) for _ in range(n_layers))
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, VOCAB_SIZE, bias=False)

    def forward(self, ids, labels=None):
        pos = torch.arange(ids.size(1), device=ids.device)
        x = self.embed(ids) + self.pos(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        if labels is None:
            return logits
        # next-token loss: position i predicts token i+1
        return F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB_SIZE), labels[:, 1:].reshape(-1))

    @torch.no_grad()
    def generate(self, ids: list[int], max_new_tokens=40, temperature=0.8, device=None,
                 fixed_len: bool = False) -> list[int]:
        """Sample ``max_new_tokens`` bytes. ``fixed_len`` right-pads every step to ``max_len`` so the model always sees
        one shape: a compiled backend (Neuron) builds one graph instead of one per length. The causal mask keeps the
        padding out of the real positions, so the tokens are the same as without padding."""
        self.eval()
        out = list(ids)
        for _ in range(max_new_tokens):
            ctx = out[-self.max_len:]
            x = torch.tensor([ctx + [0] * (self.max_len - len(ctx)) if fixed_len else ctx], device=device)
            logits = self(x)[0, len(ctx) - 1].float().cpu() / max(temperature, 1e-5)   # sample on the host
            out.append(int(torch.multinomial(F.softmax(logits, -1), 1)))
        return out[len(ids):]


# A few support-desk lines so the "fine-tune" has something real to fit.
SUPPORT_CORPUS = [
    "Q: How do I reset my password? A: Open Settings, choose Security, then Reset password.",
    "Q: Where is my invoice? A: Invoices are under Billing, then History.",
    "Q: How do I change my email? A: Open Settings, choose Profile, then edit Email.",
    "Q: My order is late. A: Check Orders for tracking; contact us if it is over 5 days late.",
    "Q: How do I cancel? A: Open Billing, choose Plan, then Cancel subscription.",
]


def batch(batch_size=4, seq_len=64, generator=None):
    """Random windows over the corpus -> (batch_size, seq_len) LongTensor."""
    text = encode(" ".join(SUPPORT_CORPUS) + " ")
    starts = torch.randint(0, len(text) - seq_len, (batch_size,), generator=generator)
    return torch.stack([torch.tensor(text[s : s + seq_len]) for s in starts.tolist()])
