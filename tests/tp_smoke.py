"""Run separately for TP1 and TP4; compare generated greedy token IDs."""
import argparse
import json
import torch
from nanovllm import LLM, SamplingParams


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    llm = LLM(args.model, tensor_parallel_size=args.tp, attention_backend="auto",
              max_model_len=512, max_num_batched_tokens=128, max_num_seqs=4,
              gpu_memory_utilization=0.3)
    assert llm.model_runner.config.hf_config.dtype == torch.float16
    assert llm.model_runner.enforce_eager
    # Preserve the engine's generation loop, but make sampling deterministic.
    llm.model_runner.sampler.forward = lambda logits, temperatures: logits.argmax(dim=-1)
    long_prompt = "Hello world. " * 100 + "The capital of France is"
    prompts = [long_prompt, "1, 2, 3, 4,", long_prompt]
    outputs = llm.generate(prompts, SamplingParams(temperature=1.0, max_tokens=24), use_tqdm=False)
    # A second generate call exercises prefix reuse after previous requests finish.
    again = llm.generate([prompts[0]], SamplingParams(temperature=1.0, max_tokens=24), use_tqdm=False)
    assert outputs[0]["token_ids"] == outputs[2]["token_ids"] == again[0]["token_ids"]
    result = {"tp": args.tp, "backend": "sdpa", "dtype": str(llm.model_runner.config.hf_config.dtype),
              "outputs": outputs, "prefix_reuse": again}
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
