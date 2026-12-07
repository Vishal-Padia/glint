import json
import sys
import time

STUDENT = "Qwen/Qwen2.5-1.5B-Instruct"
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
HEADS = ("bf16", "fp32")  # vLLM's LM head: the default, or bf16 inputs with logits accumulated and kept in fp32


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def sample(head, out, n_questions=64):
    """the student writes answers in vLLM and records its log-probability of every token it sampled"""
    from datasets import load_dataset
    from vllm import LLM, SamplingParams

    kw = {"hf_overrides": {"head_dtype": "float32"}} if head == "fp32" else {}
    llm = LLM(STUDENT, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.35, seed=0, **kw)
    rows = load_dataset("openai/gsm8k", "main", split="train").select(range(n_questions))
    msgs = [[{"role": "user", "content": r["question"] + SUFFIX}] for r in rows]
    # top_p 1.0: tokens come from the full sampler distribution, so the k3 average below estimates the KL
    params = SamplingParams(n=4, temperature=1.0, top_p=1.0, max_tokens=1024, logprobs=0)
    t = time.time()
    with open(f"{out}/samples_{head}.jsonl", "w") as f:
        for o in llm.chat(msgs, params, use_tqdm=False):
            for c in o.outputs:
                if c.token_ids:
                    lp = [d[tok].logprob for d, tok in zip(c.logprobs, c.token_ids)]
                    f.write(json.dumps({"prompt_ids": list(o.prompt_token_ids), "completion_ids": list(c.token_ids),
                                        "vllm_lp": lp}) + "\n")
    log(f"vLLM head {head}: sampled {len(rows) * 4} answers in {time.time() - t:.0f}s")


def score(out):
    """the trainer's student (fp32 master weights, bf16 autocast, as in training) scores the same tokens with
    bf16 or fp32 logits; mismatch per token is prime-rl's k3 form, exp(log r) - 1 - log r, log r = trainer - vLLM"""
    import torch
    from transformers import AutoModelForCausalLM

    from glint.distill import _pack

    student = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32).cuda().eval()
    W = student.lm_head.weight
    results = {}
    for head in HEADS:
        rows = [json.loads(l) for l in open(f"{out}/samples_{head}.jsonl")]
        sums, n_tok = {}, 0
        with torch.no_grad():
            for i in range(0, len(rows), 8):
                b = rows[i:i + 8]
                p, c = [r["prompt_ids"] for r in b], [r["completion_ids"] for r in b]
                ids, attn, keep = _pack(student, p, c)
                y = ids[:, 1:][keep[:, :-1]]
                mu = torch.tensor([x for r in b for x in r["vllm_lp"]], device="cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = student.model(ids, attention_mask=attn).last_hidden_state[keep]
                    logits = {"bf16": student.lm_head(h)}  # autocast: a bf16 matmul, bf16 logits
                logits["fp32"] = h.float() @ W.float().T  # full fp32 head
                for trainer, lg in logits.items():
                    pi = lg.float().log_softmax(-1).gather(1, y[:, None])[:, 0]
                    log_r = pi - mu
                    k = f"{head}/{trainer}"
                    sums[k + "/k3"] = sums.get(k + "/k3", 0.0) + (torch.expm1(log_r) - log_r).sum().item()
                    sums[k + "/abs"] = sums.get(k + "/abs", 0.0) + log_r.abs().sum().item()
                    sums[k + "/max"] = max(sums.get(k + "/max", 0.0), log_r.abs().max().item())
                n_tok += len(y)
        for k, v in sums.items():
            results[k] = v if k.endswith("/max") else v / n_tok
        results[f"{head}/tokens"] = n_tok
        for trainer in HEADS:
            k = f"{head}/{trainer}"
            log(f"vLLM head {head:4s} vs trainer logits {trainer:4s}: mismatch KL {results[k + '/k3']:.2e} "
                f"nats/token, mean |log ratio| {results[k + '/abs']:.4f}, max {results[k + '/max']:.3f} "
                f"({n_tok} tokens)")
    json.dump(results, open(f"{out}/mismatch.json", "w"), indent=2)


if __name__ == "__main__":
    import os

    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    if len(sys.argv) > 2:
        sample(sys.argv[2], out)
    else:
        score(out)
