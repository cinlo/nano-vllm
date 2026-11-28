<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)
## T4 / SDPA attention backend

The default `attention_backend="auto"` uses FlashAttention-2 on supported GPUs
(Ampere or newer) when `flash_attn` is installed, and otherwise selects PyTorch
SDPA's math backend. FlashAttention is optional: install this checkout with
`pip install -e .` for SDPA, or `pip install -e '.[flash-attn]'` for FlashAttention.
Install a CUDA-enabled PyTorch build compatible with your GPU first.

On Turing GPUs such as T4, `dtype="auto"` converts BF16 model weights and KV cache
to FP16. You can also explicitly request `dtype="float16"`. Explicit unsupported
BF16 and FlashAttention requests fail with an actionable error.

```python
from nanovllm import LLM, SamplingParams

if __name__ == "__main__":  # Required by multiprocessing's spawn mode for TP.
    llm = LLM(
        "/path/to/Qwen3-0.6B",
        tensor_parallel_size=4,
        attention_backend="sdpa",
        dtype="float16",
        max_model_len=512,
        max_num_batched_tokens=128,
        max_num_seqs=4,
    )
    print(llm.generate(["The capital of France is"], SamplingParams(max_tokens=32)))
```

SDPA supports variable-length prefill, chunked prefill, prefix reuse, GQA, and
paged-cache decode. It gathers each sequence's cached K/V and applies a
bottom-right causal mask when queries follow a cached prefix. This is a
correctness-oriented fallback: Python loops, host length reads, dense cache
gathers, and the math attention matrix add overhead and memory use. SDPA always
runs eagerly (CUDA Graph capture is disabled automatically); it is not intended
to match FlashAttention throughput. Start with short contexts and small batches.

Validation on a T4 GPU (the smoke test checks the automatic FP16/eager fallback):

```bash
pip install -e '.[test]'
python -m pytest -q tests/test_sdpa_attention.py
python tests/tp_smoke.py /path/to/Qwen3-0.6B --tp 4 --output /tmp/tp4.json
python tests/tp_smoke.py /path/to/Qwen3-0.6B --tp 1 --output /tmp/tp1.json
```

The smoke script uses greedy sampling for repeatable token comparisons, sends
mixed-length requests, and repeats a prompt spanning multiple cache blocks to
exercise chunked prefill and prefix reuse. Compare the output token IDs in both
JSON files. Normal generation still uses the existing stochastic sampler.
