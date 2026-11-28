import pytest
import torch

from nanovllm.layers.attention import Attention, resolve_attention_backend
from nanovllm.utils.context import reset_context, set_context


def test_auto_selects_sdpa_on_turing(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (7, 5))
    assert resolve_attention_backend("auto") == "sdpa"
    with pytest.raises(ValueError, match="Ampere"):
        resolve_attention_backend("flash_attn")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for paged cache writes")
@pytest.mark.parametrize("mode", ["prefill", "prefix", "decode"])
def test_sdpa_matches_dense_reference(mode):
    torch.manual_seed(17)
    device = "cuda"
    dtype = torch.float16
    heads, kv_heads, dim, block_size = 4, 2, 32, 4
    q_lengths = [1, 1] if mode == "decode" else [3, 2]
    k_lengths = q_lengths if mode == "prefill" else [6, 5]
    qs = [torch.randn(n, heads, dim, device=device, dtype=dtype) for n in q_lengths]
    ks = [torch.randn(n, kv_heads, dim, device=device, dtype=dtype) for n in k_lengths]
    vs = [torch.randn_like(k) for k in ks]
    attn = Attention(heads, dim, dim ** -0.5, kv_heads, backend="sdpa").to(device)
    tables = torch.tensor([[3, 1], [4, 0]], dtype=torch.int32, device=device)
    slots = []
    if mode != "prefill":
        attn.k_cache = torch.full((5, block_size, kv_heads, dim), float("nan"), device=device, dtype=dtype)
        attn.v_cache = torch.full_like(attn.k_cache, float("nan"))
        for i, (k, v) in enumerate(zip(ks, vs)):
            for pos in range(k.size(0)):
                block = int(tables[i, pos // block_size])
                # Leave new-token slots uninitialized: forward must write them.
                if pos < k.size(0) - q_lengths[i]:
                    attn.k_cache[block, pos % block_size] = k[pos]
                    attn.v_cache[block, pos % block_size] = v[pos]
                else:
                    slots.append(block * block_size + pos % block_size)
    cu_q = torch.tensor([0, q_lengths[0], sum(q_lengths)], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, k_lengths[0], sum(k_lengths)], dtype=torch.int32, device=device)
    set_context(
        mode != "decode", cu_q, cu_k,
        max(q_lengths), max(k_lengths),
        torch.tensor(slots, dtype=torch.int32, device=device),
        torch.tensor(k_lengths, dtype=torch.int32, device=device),
        tables if mode != "prefill" else None,
    )
    try:
        actual = attn(torch.cat(qs), torch.cat([k[-n:] for k, n in zip(ks, q_lengths)]),
                      torch.cat([v[-n:] for v, n in zip(vs, q_lengths)]))
    finally:
        reset_context()
    expected = []
    for q, k, v in zip(qs, ks, vs):
        q = q.float().transpose(0, 1)
        k = k.float().repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
        v = v.float().repeat_interleave(heads // kv_heads, dim=1).transpose(0, 1)
        scores = q @ k.transpose(-2, -1) / dim ** 0.5
        for row in range(q.size(1)):
            scores[:, row, k.size(1) - q.size(1) + row + 1:] = -torch.inf
        expected.append((scores.softmax(-1) @ v).transpose(0, 1))
    torch.testing.assert_close(actual.float(), torch.cat(expected), rtol=3e-3, atol=2e-3)
