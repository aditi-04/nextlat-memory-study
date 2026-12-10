"""Cache K/V for same-document, teacher-free continuation with the pinned models."""
import torch
from torch.nn import functional as F

from models.model_base import RotaryPositionEmbedding


class CachedRouteDecoder:
    def __init__(self, core):
        if core.training:
            raise ValueError("Cached navigation requires an evaluation-mode model.")
        self.core = core
        if hasattr(core, "mtp_heads"):
            head = core.mtp_heads[0]
            self.blocks = [*core.shared_trunk.blocks, head.block]
            self.norm = head.norm
        else:
            self.blocks = list(core.transformer.blocks)
            self.norm = core.transformer.norm
        self.cache = []
        self.length = 0

    def restrict(self, rows):
        self.cache = [(key[rows], value[rows]) for key, value in self.cache]

    def step(self, tokens):
        """Return last-position logits from a prefix or one newly generated turn."""
        if self.length and tokens.shape[1] != 1:
            raise ValueError("An incremental decoder step must add one token.")
        if not self.length and (tokens == self.core.config.eos_token_id).any():
            raise ValueError("Cached rollout prefixes must be within one packed document.")
        start = self.length
        end = start + tokens.shape[1]
        positions = torch.arange(start + 1, end + 1, device=tokens.device)[None, :]
        rope = self.core.rotary_embedding(positions)
        x = self.core.token_embedding(tokens)
        for i, block in enumerate(self.blocks):
            b, t, d = x.shape
            heads = block.attn.n_head
            q, k, v = block.attn.c_attn(block.ln_1(x)).split(d, dim=2)
            q, k, v = (y.reshape(b, t, heads, d // heads).transpose(1, 2) for y in (q, k, v))
            q, k = RotaryPositionEmbedding.apply(q, k, rope)
            if start:
                past_k, past_v = self.cache[i]
                k = torch.cat((past_k, k), dim=2)
                v = torch.cat((past_v, v), dim=2)
                self.cache[i] = k, v
            else:
                self.cache.append((k, v))
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=start == 0)
            attn = block.attn.c_proj(attn.transpose(1, 2).reshape(b, t, d))
            x = x + attn
            x = x + block.mlp(block.ln_2(x))
        self.length = end
        return self.core.lm_head(self.norm(x[:, -1]))
