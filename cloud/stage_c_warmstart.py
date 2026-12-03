import json
import random
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset

from e0_worker import grade_gsm8k
from stage_c_train import MAX_TOKENS, PROMPTS_PER_STEP, STUDENT, SUFFIX, TEACHER, log

# The on-policy loop takes its prompts from the front of the seed-0 shuffle (200 steps x 32 = 6,400),
# so the warm-start uses the questions after that: no question is seen by both stages.
FIRST_UNUSED = 200 * PROMPTS_PER_STEP
SFT_BATCH, SFT_LR = 32, 1e-5


def gen(out):
    from vllm import LLM, SamplingParams

    rows = list(load_dataset("openai/gsm8k", "main", split="train"))
    random.Random(0).shuffle(rows)
    rows = rows[FIRST_UNUSED:]
    log(f"gen: {len(rows)} unused GSM8K train questions; loading the teacher {TEACHER} in vLLM")
    t = time.time()
    llm = LLM(TEACHER, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    log(f"gen: vLLM up in {time.time() - t:.0f}s; greedy answers, max {MAX_TOKENS} tokens")
    t = time.time()
    msgs = [[{"role": "user", "content": r["question"] + SUFFIX}] for r in rows]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS), use_tqdm=False)
    kept = []
    for r, o in zip(rows, outs):
        c = o.outputs[0]
        # keep answers that are right and finished on their own (a truncated answer never learns to stop)
        if c.finish_reason == "stop" and grade_gsm8k({"answer": r["answer"].split("####")[-1].strip()}, c.text):
            kept.append({"prompt_ids": list(o.prompt_token_ids), "completion_ids": list(c.token_ids)})
    (Path(out) / "warmstart.jsonl").write_text("".join(json.dumps(k) + "\n" for k in kept))
    lens = [len(k["completion_ids"]) for k in kept]
    log(f"gen: kept {len(kept)}/{len(rows)} ({len(kept) / len(rows):.1%}) correct, finished answers, "
        f"mean len {sum(lens) / len(lens):.0f} tokens, {time.time() - t:.0f}s")


def sft(out):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from glint.distill import sft_loss, train_step

    data = [json.loads(l) for l in (Path(out) / "warmstart.jsonl").read_text().splitlines()]
    random.Random(0).shuffle(data)
    steps = len(data) // SFT_BATCH  # one epoch; the last partial batch is dropped
    log(f"sft: {len(data)} teacher answers, {steps} steps x {SFT_BATCH}, AdamW lr {SFT_LR}, one epoch")
    student = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32).cuda()
    student.gradient_checkpointing_enable()
    student.train()
    optimizer = torch.optim.AdamW(student.parameters(), lr=SFT_LR, weight_decay=0.0)

    # Check sft_loss against Hugging Face's own loss (labels=-100 on the prompt) on one answer.
    d = data[0]
    ids = torch.tensor([d["prompt_ids"] + d["completion_ids"]], device="cuda")
    labels = ids.clone()
    labels[0, :len(d["prompt_ids"])] = -100
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ref = student(ids, labels=labels).loss.item()
        got = sft_loss(student, [d["prompt_ids"]], [d["completion_ids"]]).item()
    log(f"sft: check vs HF loss: ours {got:.4f}, HF {ref:.4f}")
    assert abs(got - ref) < 2e-2, "sft_loss disagrees with the Hugging Face loss"

    t = time.time()
    for step in range(steps):
        batch = data[step * SFT_BATCH:(step + 1) * SFT_BATCH]
        m = train_step(student, None, optimizer, [b["prompt_ids"] for b in batch], [b["completion_ids"] for b in batch])
        log(f"sft step {step + 1:2d}/{steps}  ce {m['ce']:.4f}  grad_norm {m['grad_norm']:.3f}  "
            f"{m['tokens']} tokens  {time.time() - t:.0f}s")

    log(f"sft: saving the warm-started student in bf16 to {out}/warm")
    student.to(torch.bfloat16).save_pretrained(Path(out) / "warm")
    AutoTokenizer.from_pretrained(STUDENT).save_pretrained(Path(out) / "warm")


if __name__ == "__main__":
    Path(sys.argv[2]).mkdir(parents=True, exist_ok=True)
    {"gen": gen, "sft": sft}[sys.argv[1]](sys.argv[2])
