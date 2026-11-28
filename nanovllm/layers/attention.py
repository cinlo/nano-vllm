import importlib.util

import torch
from torch import nn
import triton
import triton.language as tl

import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from nanovllm.utils.context import get_context


def resolve_attention_backend(backend: str) -> str:
    if backend == "sdpa":
        return backend
    supported = torch.cuda.get_device_capability()[0] >= 8
    installed = importlib.util.find_spec("flash_attn") is not None
    if backend == "auto":
        return "flash_attn" if supported and installed else "sdpa"
    if backend != "flash_attn":
        raise ValueError(f"Unknown attention backend: {backend}")
    if not supported:
        raise ValueError("FlashAttention-2 requires Ampere or newer; use attention_backend='sdpa' on T4.")
    if not installed:
        raise ImportError("Install nano-vllm[flash-attn] or use attention_backend='sdpa'.")
    return backend


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)
    slot = tl.load(slot_mapping_ptr + idx)
    if slot == -1: return
    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)
    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)
    cache_offsets = slot * D + tl.arange(0, D)
    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    N, num_heads, head_dim = key.shape
    D = num_heads * head_dim
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    assert slot_mapping.numel() == N
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


class Attention(nn.Module):

    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
        backend="sdpa",
    ):
        super().__init__()
        self.backend = backend
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads
        self.k_cache = self.v_cache = torch.tensor([])

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        if self.backend == "sdpa":
            return self.forward_sdpa(q, k, v, context)
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
        if context.is_prefill:
            if context.block_tables is not None:    # prefix cache
                k, v = k_cache, v_cache
            o = flash_attn_varlen_func(q, k, v,
                                       max_seqlen_q=context.max_seqlen_q, cu_seqlens_q=context.cu_seqlens_q,
                                       max_seqlen_k=context.max_seqlen_k, cu_seqlens_k=context.cu_seqlens_k,
                                       softmax_scale=self.scale, causal=True, block_table=context.block_tables)
        else:    # decode
            o = flash_attn_with_kvcache(q.unsqueeze(1), k_cache, v_cache,
                                        cache_seqlens=context.context_lens, block_table=context.block_tables, 
                                        softmax_scale=self.scale, causal=True)
        return o

    def gather_cache(self, cache, block_table, length):
        block_size = cache.size(1)
        blocks = block_table[:(length + block_size - 1) // block_size].long()
        return cache.index_select(0, blocks).flatten(0, 1)[:length]

    def forward_sdpa(self, q, k, v, context):
        # Python sequence loops and host length reads intentionally require eager mode.
        if context.is_prefill:
            q_offsets = context.cu_seqlens_q.tolist()
            k_offsets = context.cu_seqlens_k.tolist()
        else:
            q_offsets = list(range(q.size(0) + 1))
            lengths = context.context_lens.tolist()
            k_offsets = [0]
            for length in lengths:
                k_offsets.append(k_offsets[-1] + length)
        outputs = []
        with sdpa_kernel(SDPBackend.MATH):
            for i in range(len(q_offsets) - 1):
                qi = q[q_offsets[i]:q_offsets[i + 1]]
                length = k_offsets[i + 1] - k_offsets[i]
                if context.block_tables is not None:
                    ki = self.gather_cache(self.k_cache, context.block_tables[i], length)
                    vi = self.gather_cache(self.v_cache, context.block_tables[i], length)
                else:
                    ki = k[k_offsets[i]:k_offsets[i + 1]]
                    vi = v[k_offsets[i]:k_offsets[i + 1]]
                # Explicit GQA expansion also works on older SDPA math implementations.
                repeats = self.num_heads // self.num_kv_heads
                ki = ki.repeat_interleave(repeats, dim=1)
                vi = vi.repeat_interleave(repeats, dim=1)
                mask = None
                causal = qi.size(0) == length
                if not causal:
                    # Queries follow the cached prefix: use bottom-right causality,
                    # unlike SDPA's upper-left is_causal mask for non-square inputs.
                    positions = torch.arange(qi.size(0), device=q.device) + length - qi.size(0)
                    mask = torch.arange(length, device=q.device)[None, :] <= positions[:, None]
                out = F.scaled_dot_product_attention(
                    qi.transpose(0, 1).unsqueeze(0),
                    ki.transpose(0, 1).unsqueeze(0),
                    vi.transpose(0, 1).unsqueeze(0),
                    attn_mask=mask, is_causal=causal, dropout_p=0.0, scale=self.scale,
                )
                outputs.append(out.squeeze(0).transpose(0, 1))
        return torch.cat(outputs, dim=0)
