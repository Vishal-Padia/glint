import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM

from glint.distill import kl_loss

STUDENT, TEACHER = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"
N = 32


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def main(rollouts):
    log(f"=== setup: reading E0 rollouts from {rollouts}")
    rows = [json.loads(l) for l in open(rollouts)][:N]
    prompts, completions = [r["prompt_ids"] for r in rows], [r["completion_ids"] for r in rows]
    lens = [len(p) + len(c) for p, c in zip(prompts, completions)]
    log(f"{N} student GSM8K rollouts from E0, lengths {min(lens)}-{max(lens)}, {sum(map(len, completions))} completion tokens")

    t = time.time()
    log(f"=== setup: loading student {STUDENT}")
    student = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.bfloat16).cuda()
    log(f"student loaded in {time.time() - t:.0f}s, GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    t = time.time()
    log(f"=== setup: loading teacher {TEACHER} (frozen)")
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    log(f"teacher loaded in {time.time() - t:.0f}s, GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")

    # 1. Batched (padded) vs one sequence at a time (no padding), token-weighted.
    log(f"=== check 1/3: kl_loss on {N} padded sequences vs one at a time (tests padding + keep mask)")
    with torch.no_grad():
        batched = kl_loss(student, teacher, prompts, completions).item()
        per_seq = sum(kl_loss(student, teacher, [p], [c]).item() * len(c) for p, c in zip(prompts, completions))
        per_seq /= sum(map(len, completions))
    rel = abs(batched - per_seq) / per_seq
    log(f"check 1: batched {batched:.5f} vs per-sequence {per_seq:.5f} nats/token, rel diff {rel:.1e}")

    # 2. Gradients reach the student (head = tied embeddings, and the first layer), never the teacher.
    log("=== check 2/3: backward on 4 sequences, then inspect student and teacher grads")
    kl_loss(student, teacher, prompts[:4], completions[:4]).backward()
    g_head = student.lm_head.weight.grad
    g_l0 = student.model.layers[0].self_attn.q_proj.weight.grad
    ok_grads = all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in (g_head, g_l0))
    teacher_clean = all(p.grad is None for p in teacher.parameters())
    log(f"check 2: student grads finite and non-zero: {ok_grads} (|g_head| {g_head.norm():.3e}, "
        f"|g_layer0.q| {g_l0.norm():.3e}); teacher has no grads: {teacher_clean}")

    # 3. Memory and time per micro-batch, without and with gradient checkpointing.
    def measure(mb):
        student.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        t = time.time()
        log(f"micro-batch {mb}: running fwd+bwd (checkpointing={student.is_gradient_checkpointing})")
        try:
            kl_loss(student, teacher, prompts[:mb], completions[:mb]).backward()
        except torch.OutOfMemoryError:
            return "OOM"
        torch.cuda.synchronize()
        toks = sum(len(p) + len(c) for p, c in zip(prompts[:mb], completions[:mb]))
        return f"{time.time() - t:5.2f} s, peak extra {(torch.cuda.max_memory_allocated() - base) / 2**30:5.1f} GiB ({toks} real tokens)"

    log("=== check 3/3: fwd+bwd time and peak memory per micro-batch, without then with gradient checkpointing")
    for ckpt in (False, True):
        if ckpt:
            student.gradient_checkpointing_enable()
            student.train()  # HF only checkpoints in training mode
        for mb in (4, 8, 16, 32):
            log(f"check 3: checkpointing={ckpt!s:5} micro-batch {mb:2d}: {measure(mb)}")

    log("=== verdict")
    assert rel < 2e-2 and ok_grads and teacher_clean, "kl_loss checks failed"
    log("KL_LOSS OK")


if __name__ == "__main__":
    main(sys.argv[1])
