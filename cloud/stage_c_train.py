import json
import random
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

from e0_worker import grade_gsm8k
from glint.distill import kl_loss, train

STUDENT, TEACHER = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
PROMPTS_PER_STEP, N, MAX_TOKENS = 32, 4, 1024


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def main(out, steps, eval_every, eval_n, lr, init=STUDENT):
    Path(out).mkdir(parents=True, exist_ok=True)
    metrics = open(Path(out) / "metrics.jsonl", "a")
    log(f"output: {out}; {steps} steps x {PROMPTS_PER_STEP} prompts x {N} answers, lr {lr}, "
        f"eval every {eval_every} steps on {eval_n} GSM8K test questions")

    log("=== setup: GSM8K train (shuffled, seed 0) and test")
    train_rows = list(load_dataset("openai/gsm8k", "main", split="train"))
    random.Random(0).shuffle(train_rows)
    all_test = list(load_dataset("openai/gsm8k", "main", split="test"))
    test_rows = all_test[:eval_n]
    need = steps * PROMPTS_PER_STEP
    assert need <= len(train_rows), f"{need} prompts needed, GSM8K train has {len(train_rows)}"
    log(f"{len(train_rows)} train questions ({need} used), {len(test_rows)} test questions")

    t = time.time()
    log(f"=== setup: vLLM engine for {init}, in-process, gpu_memory_utilization=0.35")
    llm = LLM(init, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.35, seed=0)
    log(f"vLLM up in {time.time() - t:.0f}s, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the GPU")

    t = time.time()
    log(f"=== setup: student {init} in fp32 (master weights), teacher {TEACHER} in bf16 (frozen)")
    student = AutoModelForCausalLM.from_pretrained(init, dtype=torch.float32).cuda()
    student.gradient_checkpointing_enable()
    student.train()  # HF only checkpoints in training mode
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    log(f"loaded in {time.time() - t:.0f}s, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the GPU")

    def chat(rows):
        return [[{"role": "user", "content": r["question"] + SUFFIX}] for r in rows]

    def items(rows):
        return [{"answer": r["answer"].split("####")[-1].strip()} for r in rows]

    eval_msgs, eval_items = chat(test_rows), items(test_rows)

    def evaluate(eval_msgs=eval_msgs, eval_items=eval_items):
        # Greedy answers from the current student (vLLM holds its synced weights), graded like E0,
        # then the exact reverse KL to the teacher on those answers, token-weighted.
        log(f"eval: greedy answers on {len(eval_msgs)} test questions")
        t = time.time()
        outs = llm.chat(eval_msgs, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS), use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
        acc = sum(grade_gsm8k(it, tx) for it, tx in zip(eval_items, texts)) / len(texts)
        pairs = [(list(o.prompt_token_ids), list(o.outputs[0].token_ids)) for o in outs if o.outputs[0].token_ids]
        student.eval()
        kl_sum, tokens = 0.0, 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(pairs), 16):
                p, c = zip(*pairs[i:i + 16])
                n_tok = sum(map(len, c))
                kl_sum += kl_loss(student, teacher, list(p), list(c)).item() * n_tok
                tokens += n_tok
        student.train()
        lens = [len(c) for _, c in pairs]
        return {"eval_acc": acc, "eval_kl": kl_sum / tokens, "eval_mean_len": sum(lens) / len(lens),
                "eval_truncated": sum(o.outputs[0].finish_reason == "length" for o in outs),
                "t_eval": time.time() - t}

    def record(m):
        metrics.write(json.dumps(m) + "\n")
        metrics.flush()
        if "eval_acc" in m:
            log(f"=== eval @ step {m['step']}: GSM8K acc {m['eval_acc']:.1%}, held-out KL {m['eval_kl']:.4f} "
                f"nats/token, mean len {m['eval_mean_len']:.0f}, {m['eval_truncated']} truncated, {m['t_eval']:.0f}s")
        else:
            log(f"step {m['step']:3d}/{steps}  kl {m['kl']:.4f}  grad_norm {m['grad_norm']:.3f}  "
                f"{m['completions']} answers, mean len {m['mean_len']:.0f}, {m['truncated']} truncated  "
                f"sample {m['t_sample']:.1f}s train {m['t_train']:.1f}s sync {m['t_sync']:.2f}s  "
                f"peak GPU (torch) {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    batches = (chat(train_rows[i * PROMPTS_PER_STEP:(i + 1) * PROMPTS_PER_STEP]) for i in range(steps))
    log("=== training (step 0 = eval before any update)")
    t = time.time()
    train(student, teacher, llm, optimizer, batches, evaluate, eval_every, N, MAX_TOKENS, log=record)
    log(f"=== done: {steps} steps in {(time.time() - t) / 60:.1f} min; metrics in {out}/metrics.jsonl")

    log(f"=== final eval on the full GSM8K test set ({len(all_test)} questions; E0 student baseline: 74.8%, KL 0.115)")
    final = evaluate(chat(all_test), items(all_test))
    metrics.write(json.dumps({"step": steps, "final_full_test": True, **final}) + "\n")
    metrics.flush()
    log(f"final: GSM8K acc {final['eval_acc']:.1%}, held-out KL {final['eval_kl']:.4f} nats/token, "
        f"mean len {final['eval_mean_len']:.0f}, {final['eval_truncated']} truncated, {final['t_eval']:.0f}s")

    t = time.time()
    log(f"=== saving the student in bf16 to {out}/student")
    student.to(torch.bfloat16).save_pretrained(Path(out) / "student")
    AutoTokenizer.from_pretrained(STUDENT).save_pretrained(Path(out) / "student")
    log(f"saved in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), *sys.argv[6:])
