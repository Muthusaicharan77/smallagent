"""Attention and key/value cache for long prompts on GPUs without flash attention (T4)."""
from __future__ import annotations


def one_token_attention(module, query, key, value, attention_mask, scaling=None, **kwargs):
    """Attention of one new token per sequence, with grouped key/value heads left unexpanded.

    Transformers copies every key and value once per query head for each generated token. With a
    7,000-token history that copy, not the model weights, dominates decoding time on a T4.
    """
    import torch

    batch, heads, _, dim = query.shape
    groups = key.shape[1]
    query = query.reshape(batch, groups, heads // groups, dim)
    scores = torch.matmul(query, key.transpose(-1, -2)) * (dim ** -0.5 if scaling is None else scaling)
    if attention_mask is not None:
        mask = attention_mask[..., :key.shape[-2]]
        scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(value.dtype)
    return torch.matmul(weights, value).reshape(batch, 1, heads, dim), None


def install() -> None:
    """Use one_token_attention for single-token steps of every model loaded with attn "sdpa"."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_utils import AttentionInterface

    def forward(module, query, key, value, attention_mask, **kwargs):
        one = query.shape[2] == 1 and not module.training
        return (one_token_attention if one else sdpa_attention_forward)(
            module, query, key, value, attention_mask, **kwargs)

    AttentionInterface.register("sdpa", forward)


def buffer_cache(slack: int = 512):
    """A DynamicCache whose layers append in place, reallocating only every `slack` tokens."""
    import torch
    from transformers.cache_utils import DynamicCache, DynamicLayer

    class BufferLayer(DynamicLayer):
        def update(self, key_states, value_states, cache_kwargs=None):
            if not self.is_initialized:
                self.lazy_initialization(key_states)
                self._buffers = None
            old = self.get_seq_length()
            new = old + key_states.shape[-2]
            if self._buffers is None or self._buffers[0].shape[-2] < new:
                grown = []
                for have, states in ((self.keys, key_states), (self.values, value_states)):
                    b, h, _, d = states.shape
                    buf = torch.empty((b, h, new + slack, d), dtype=states.dtype, device=states.device)
                    if old:
                        buf[:, :, :old] = have
                    grown.append(buf)
                self._buffers = grown
            for buf, states in zip(self._buffers, (key_states, value_states)):
                buf[:, :, old:new] = states
            self.keys, self.values = (buf[:, :, :new] for buf in self._buffers)
            return self.keys, self.values

    cache = DynamicCache()
    cache.layer_class_to_replicate = BufferLayer
    return cache
