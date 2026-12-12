import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import Config

Cache = tuple[Tensor, Tensor]


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.dim = c.width // c.heads
        self.kv_width = self.dim * c.kv_heads
        self.qkv = nn.Linear(c.width, c.width + 2 * self.kv_width, bias=False)
        self.out = nn.Linear(c.width, c.width, bias=False)
        inv = 10000 ** (-torch.arange(0, self.dim, 2).float() / self.dim)
        angles = torch.outer(torch.arange(c.context), inv)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def rotate(self, x: Tensor, offset: int) -> Tensor:
        end = offset + x.size(2)
        co, si = self.cos[offset:end].to(x.dtype), self.sin[offset:end].to(x.dtype)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * co - b * si, a * si + b * co), dim=-1)

    def forward(self, x: Tensor, past: Cache | None) -> tuple[Tensor, Cache]:
        batch, length, _ = x.shape
        q, k, v = [part.reshape(batch, length, -1, self.dim).transpose(1, 2)
                   for part in self.qkv(x).split((self.c.width, self.kv_width, self.kv_width), -1)]
        offset = 0 if past is None else past[0].size(2)
        q, k = self.rotate(q, offset), self.rotate(k, offset)
        mask = None
        if past is not None:
            k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
            if length > 1:
                pos = torch.arange(length, device=x.device) + offset
                mask = torch.arange(offset + length, device=x.device) <= pos[:, None]
        groups = self.c.heads // self.c.kv_heads
        mixed = F.scaled_dot_product_attention(q, k.repeat_interleave(groups, 1),
                v.repeat_interleave(groups, 1), attn_mask=mask, is_causal=past is None,
                dropout_p=self.c.dropout if self.training else 0.0)
        return self.out(mixed.transpose(1, 2).reshape(batch, length, -1)), (k, v)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.attention = Attention(c)
        self.pre_attn = nn.RMSNorm(c.width, eps=1e-5)
        self.pre_ff = nn.RMSNorm(c.width, eps=1e-5)
        self.up = nn.Linear(c.width, 2 * c.intermediate, bias=False)
        self.down = nn.Linear(c.intermediate, c.width, bias=False)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x: Tensor, past: Cache | None = None) -> tuple[Tensor, Cache]:
        value, cache = self.attention(self.pre_attn(x), past)
        x = x + self.dropout(value)
        gate, value = self.up(self.pre_ff(x)).chunk(2, dim=-1)
        return x + self.dropout(self.down(F.silu(gate) * value)), cache


class Decoder(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab, config.width)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.RMSNorm(config.width, eps=1e-5)
        self.output = nn.Linear(config.width, config.vocab, bias=False)
        if config.tied:
            self.output.weight = self.embedding.weight
        for p in self.parameters():
            if p.ndim > 1:
                nn.init.normal_(p, std=0.02)

    def forward(self, ids: Tensor, past: list[Cache] | None = None,
                cache: bool = False) -> tuple[Tensor, list[Cache]]:
        if past is not None and len(past) != len(self.layers):
            raise ValueError("Cache must contain one entry per layer")
        offset = past[0][0].size(2) if past else 0
        if ids.size(1) == 0 or ids.size(1) + offset > self.config.context:
            raise ValueError("Sequence outside configured context")
        x = self.embedding(ids)
        result = []
        for i, block in enumerate(self.layers):
            state = None if past is None else past[i]
            if self.config.checkpointing and self.training:
                x, kv = checkpoint(block, x, state, use_reentrant=False)
            else:
                x, kv = block(x, state)
            if cache:
                result.append(kv)
        return self.output(self.norm(x)), result
