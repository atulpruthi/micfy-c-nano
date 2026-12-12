from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Config:
    vocab: int
    context: int
    width: int
    layers: int
    heads: int
    kv_heads: int
    intermediate: int
    tied: bool = True
    dropout: float = 0.0
    checkpointing: bool = False

    def __post_init__(self):
        if min(self.vocab, self.context, self.width, self.layers, self.heads,
               self.kv_heads, self.intermediate) <= 0:
            raise ValueError("Model dimensions must be positive")
        if self.width % (2 * self.heads) or self.heads % self.kv_heads:
            raise ValueError("RoPE needs even head width and GQA needs divisible head counts")
        if not 0 <= self.dropout < 1:
            raise ValueError("Dropout must be in [0, 1)")

    @property
    def parameters(self) -> int:
        d = self.width
        attention = 2 * d * d + 2 * d * d * self.kv_heads // self.heads
        return (1 if self.tied else 2) * self.vocab * d + d + self.layers * (
            attention + 3 * d * self.intermediate + 2 * d)

    @classmethod
    def from_budget(cls, target: int, vocab: int, context: int, head_dim: int = 64,
                    group_size: int = 2, **options) -> "Config":
        if min(target, head_dim, group_size) <= 0 or head_dim % 2:
            raise ValueError("Invalid parameter budget or attention geometry")
        candidates = []
        for layers in range(2, 65):
            for heads in range(group_size, 65, group_size):
                width = heads * head_dim
                base = cls(vocab, context, width, layers, heads, heads // group_size, 64, **options)
                ideal = 64 + (target - base.parameters) / (3 * width * layers)
                ff = max(64, round(ideal / 64) * 64)
                if 2 * width <= ff <= 4 * width:
                    cfg = cls(vocab, context, width, layers, heads, heads // group_size, ff, **options)
                    score = abs(cfg.parameters / target - 1) + 0.01 * abs(math.log(ff / (8 * width / 3)))
                    # Favor balanced depth and width when several shapes fit the budget.
                    score += 0.025 * abs(math.log(layers / (width / 32)))
                    candidates.append((score, cfg))
        if not candidates:
            raise ValueError("Budget outside the supported architecture search space")
        return min(candidates, key=lambda item: item[0])[1]
