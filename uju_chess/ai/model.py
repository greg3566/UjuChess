"""Chessformer (GAB-4M of arXiv 2605.19091, reimplemented after github.com/CSSLab/maia3) over the 49 squares and
3 special tokens. Needs torch >= 2.4.

Outputs: policy logits per output index of encode.py, then the value logit x, V = tanh(x / 2).
A policy scores moves q(from) . k(to), Produce q_product(from) . k(to), Promote and Harvest q(from) . k(their token),
and ending the turn from its own token.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from uju_chess.ai.encode import AREA, CHANNELS, SCALARS
from uju_chess.rules import ACTIONS, SIZE, WHITE, Harvest, Piece, Produce, Promote

PROMOTE, HARVEST, END = range(AREA, AREA + 3)  # special tokens after the squares
TOKENS = AREA + 3
PRODUCTS = list(dict.fromkeys(a.product for a in ACTIONS if isinstance(a, Produce)))
PAD = AREA * (AREA + 2) + len(PRODUCTS) * AREA * AREA  # a 0 for squares off the board
GAB_DIMS = 8, 32, 32  # d1 per token, d2, d3


def position(a, f, r):
    """Position of action a from square (f, r) in [from x (square, Promote, Harvest), product x from x to, PAD]."""
    src, t = f * SIZE + r, a.target(f, r, Piece(WHITE))
    if isinstance(a, (Promote, Harvest)):
        return src * (AREA + 2) + (HARVEST if isinstance(a, Harvest) else PROMOTE)
    if t is None:
        return PAD
    dst = t[0] * SIZE + t[1]
    if isinstance(a, Produce):
        return AREA * (AREA + 2) + (PRODUCTS.index(a.product) * AREA + src) * AREA + dst
    return src * (AREA + 2) + dst


class GAB(nn.Module):
    """Geometric attention bias; the last projection is shared by all blocks."""

    def __init__(self, dim, heads):
        super().__init__()
        d1, d2, d3 = GAB_DIMS
        self.heads = heads
        self.sm1 = nn.Linear(dim, d1)
        self.net = nn.Sequential(nn.Linear(TOKENS * d1, d2), nn.GELU(), nn.LayerNorm(d2),
                                 nn.Linear(d2, heads * d3), nn.GELU(), nn.LayerNorm(heads * d3))

    def forward(self, x, shared):
        y = self.net(self.sm1(x).flatten(1)).view(x.shape[0], self.heads, -1)
        return (y @ shared.T).view(x.shape[0], self.heads, TOKENS, TOKENS)


class Block(nn.Module):
    """Post-LN with RMSNorm, no attention biases."""

    def __init__(self, dim, heads, mlp):
        super().__init__()
        self.heads = heads
        self.qkv, self.out = nn.Linear(dim, 3 * dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.gab = GAB(dim, heads)
        self.ff = nn.Sequential(nn.Linear(dim, mlp), nn.GELU(), nn.Linear(mlp, dim))
        self.norm1, self.norm2 = nn.RMSNorm(dim), nn.RMSNorm(dim)

    def forward(self, x, shared):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=self.gab(x, shared).to(q.dtype))
        x = self.norm1(x + self.out(a.transpose(1, 2).reshape(b, n, d)))
        return self.norm2(x + self.ff(x))


class Policy(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.query, self.key = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim, bias=False)
        self.produce = nn.Linear(dim, len(PRODUCTS) * dim, bias=False)
        self.end = nn.Linear(dim, 1)

    def forward(self, x, gather):
        b = x.shape[0]
        q, k = self.query(x[:, :AREA]), self.key(x[:, :AREA + 2])
        p = self.produce(x[:, :AREA]).view(b, AREA, len(PRODUCTS), -1).transpose(1, 2)
        logits = torch.cat([(q @ k.transpose(1, 2)).flatten(1), (p @ k[:, None, :AREA].transpose(2, 3)).flatten(1),
                            q.new_zeros(b, 1)], 1) / math.sqrt(q.shape[2])
        return torch.cat([logits[:, gather], self.end(x[:, END])], 1)


class Net(nn.Module):
    def __init__(self, dim=256, layers=8, heads=8, mlp=256):
        super().__init__()
        self.config = dict(dim=dim, layers=layers, heads=heads, mlp=mlp)
        self.embed = nn.Linear(CHANNELS + SCALARS, dim)  # each square with the scalars, like Chessformer's Elo
        self.special = nn.Parameter(torch.randn(TOKENS - AREA, dim) * 0.02)
        self.shared = nn.Parameter(nn.init.xavier_normal_(torch.empty(TOKENS * TOKENS, GAB_DIMS[2])))
        self.blocks = nn.ModuleList(Block(dim, heads, mlp) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.policy = Policy(dim)
        self.value = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 1))
        self.register_buffer("gather", torch.tensor(
            [position(a, f, r) for a in ACTIONS for f in range(SIZE) for r in range(SIZE)]), persistent=False)

    def forward(self, planes, scalars, value_only=False):
        """planes (B, CHANNELS * AREA), scalars (B, SCALARS) -> policy logits (B, OUTPUTS), value logit (B,); or
        only the value logit"""
        b = planes.shape[0]
        x = torch.cat([planes.view(b, CHANNELS, AREA).transpose(1, 2), scalars.unsqueeze(1).expand(-1, AREA, -1)], 2)
        x = torch.cat([self.embed(x), self.special.expand(b, -1, -1)], 1)
        for block in self.blocks:
            x = block(x, self.shared)
        x = self.norm(x)
        value = self.value(x[:, :AREA].mean(1)).squeeze(1)
        return value if value_only else (self.policy(x, self.gather), value)

    def save(self, path, **extra):
        torch.save(dict(config=self.config, state=self.state_dict(), **extra), path)

    @classmethod
    def load(cls, path, device="cpu"):
        ckpt = torch.load(path, map_location=device, weights_only=True)
        net = cls(**ckpt["config"]).to(device)
        net.load_state_dict(ckpt["state"])
        return net.eval()
