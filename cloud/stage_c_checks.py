import json
import sys
import time

import torch
from transformers import AutoModelForCausalLM

from glint.distill import kl_loss, sample, sampled_kl_loss, sync_weights, train_step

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


def overfit(rollouts, steps=30, lr=1e-5):
    log(f"=== setup: reading E0 rollouts from {rollouts}")
    rows = [json.loads(l) for l in open(rollouts)][:N]
    prompts, completions = [r["prompt_ids"] for r in rows], [r["completion_ids"] for r in rows]
    log(f"fixed batch: {N} sequences, {sum(map(len, completions))} completion tokens, reused every step")

    t = time.time()
    log(f"=== setup: loading student {STUDENT} in fp32 (master weights)")
    student = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32).cuda()
    student.gradient_checkpointing_enable()
    student.train()  # HF only checkpoints in training mode
    log(f"student loaded in {time.time() - t:.0f}s, GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    t = time.time()
    log(f"=== setup: loading teacher {TEACHER} in bf16 (frozen)")
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    log(f"teacher loaded in {time.time() - t:.0f}s, GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    log(f"optimizer: AdamW lr={lr}, no weight decay; micro-batch 16, grad clip 1.0")

    log(f"=== overfit: {steps} steps on the same batch")
    history = []
    for step in range(1, steps + 1):
        t = time.time()
        out = train_step(student, teacher, optimizer, prompts, completions)
        torch.cuda.synchronize()
        history.append(out["kl"])
        log(f"step {step:2d}/{steps}  kl {out['kl']:.5f}  grad_norm {out['grad_norm']:.3f}  "
            f"{time.time() - t:.2f}s  GPU mem {torch.cuda.memory_allocated() / 2**30:.1f} GiB "
            f"(peak {torch.cuda.max_memory_allocated() / 2**30:.1f})")

    log("=== verdict")
    log(f"kl: step 1 {history[0]:.5f} -> step {steps} {history[-1]:.5f} ({history[-1] / history[0]:.0%} of start)")
    assert all(map(lambda x: x == x, history)), "NaN in kl"
    assert history[-1] < 0.5 * history[0], "kl did not halve on a fixed batch"
    log("OVERFIT OK")


def sync(rollouts, n_seqs=4, noise=0.5):
    from datasets import load_dataset
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    rows = [json.loads(l) for l in open(rollouts)][:N]
    prompts, completions = [r["prompt_ids"] for r in rows], [r["completion_ids"] for r in rows]
    seqs = [p + c for p, c in zip(prompts[:n_seqs], completions[:n_seqs])]
    starts = [len(p) for p in prompts[:n_seqs]]

    t = time.time()
    log(f"=== setup: vLLM engine for {STUDENT}, in-process, gpu_memory_utilization=0.35")
    llm = LLM(STUDENT, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.35, seed=0)
    log(f"vLLM up in {time.time() - t:.0f}s, torch sees {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated "
        f"(vLLM's own pool not included), {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the GPU")

    t = time.time()
    log(f"=== setup: loading student {STUDENT} in fp32 (master weights) + teacher {TEACHER} in bf16")
    student = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32).cuda()
    student.gradient_checkpointing_enable()
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    log(f"loaded in {time.time() - t:.0f}s, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the GPU")

    # Log-prob of each completion token under vLLM and under the HF student; same tokens, compare.
    def vllm_lp():
        params = SamplingParams(max_tokens=1, prompt_logprobs=1)
        outs = llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs], params, use_tqdm=False)
        return [torch.tensor([d[tok].logprob for d, tok in zip(o.prompt_logprobs[p:], s[p:])])
                for o, s, p in zip(outs, seqs, starts)]

    @torch.no_grad()
    def hf_lp():
        student.eval()
        res = []
        for s, p in zip(seqs, starts):
            ids = torch.tensor([s], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = student(ids).logits[0, p - 1:-1].float()
            res.append(logits.log_softmax(-1).gather(1, ids[0, p:, None])[:, 0].cpu())
        student.train()
        return res

    def gap(a, b):  # mean |log-prob difference| per completion token
        return (torch.cat(a) - torch.cat(b)).abs().mean().item()

    def do_sync(why):
        torch.cuda.synchronize()
        t = time.time()
        sync_weights(student, llm)
        torch.cuda.synchronize()
        log(f"sync_weights ({why}) took {time.time() - t:.2f}s")

    n_tok = sum(len(s) - p for s, p in zip(seqs, starts))
    log(f"comparing per-token log-probs on {n_seqs} E0 sequences ({n_tok} completion tokens)")

    log("=== check 1/4: fresh engine vs fresh HF student (same weights, so only bf16 noise)")
    base = gap(vllm_lp(), hf_lp())
    log(f"check 1: |vLLM - HF| {base:.4f} nats/token  <- the noise floor")

    log(f"=== check 2/4: add noise ({noise} x each tensor's std) to the HF student, sync, compare")
    original = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
    with torch.no_grad():
        for p_ in student.parameters():
            p_.add_(torch.randn_like(p_) * p_.std() * noise)
    stale = gap(vllm_lp(), hf_lp())
    do_sync("noisy weights")
    synced = gap(vllm_lp(), hf_lp())
    log(f"check 2: before sync |vLLM - HF| {stale:.4f}, after sync {synced:.4f}")

    log("=== check 3/4: restore the original weights, sync back, one real train_step (lr 1e-5), sync")
    student.load_state_dict(original)
    del original
    do_sync("restore original")
    restored = gap(vllm_lp(), hf_lp())
    log(f"check 3: after restoring |vLLM - HF| {restored:.4f} (should be back at the noise floor {base:.4f})")
    before_step = vllm_lp()
    optimizer = torch.optim.AdamW(student.parameters(), lr=1e-5, weight_decay=0.0)
    out = train_step(student, teacher, optimizer, prompts, completions)
    log(f"train_step: kl {out['kl']:.5f} grad_norm {out['grad_norm']:.3f}, "
        f"peak GPU (torch) {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
        f"{torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the GPU")
    after_step_hf = hf_lp()
    stale_step = gap(before_step, after_step_hf)
    do_sync("after train_step")
    synced_step = gap(vllm_lp(), after_step_hf)
    log(f"check 3: one real step: stale vLLM vs new HF {stale_step:.4f}, synced vLLM vs new HF {synced_step:.4f}")

    log("=== check 4/4: sample() smoke test on 8 GSM8K train questions, n=4")
    gsm = load_dataset("openai/gsm8k", "main", split="train").select(range(8))
    messages = [[{"role": "user", "content": r["question"] + "\nPlease reason step by step, "
                  "and put your final answer within \\boxed{}."}] for r in gsm]
    t = time.time()
    p_ids, c_ids, texts = sample(llm, messages, n=4, max_tokens=1024)
    lens = [len(c) for c in c_ids]
    log(f"check 4: {len(c_ids)} completions in {time.time() - t:.1f}s, lengths {min(lens)}-{max(lens)} "
        f"(mean {sum(lens) / len(lens):.0f}), {len(set(texts))} distinct texts")
    log(f"check 4: first completion: {texts[0][:200]!r}")

    log("=== verdict")
    # Check 2 is logged, not asserted: a 0.5-std-noise model is chaotic, so bf16 vs fp32 rounding alone
    # gives a big gap there. The restore and the real step are the tests that matter.
    ok = (stale > 2 * synced and restored < 2 * base + 1e-3 and synced_step < 2 * base + 1e-3
          and stale_step > 3 * synced_step and len(c_ids) == 32 and len(set(texts)) > 1)
    assert ok, "sync checks failed"
    log("SYNC OK")


def sampled(rollouts, n_questions=64, micro_batch=16):
    """sampled_kl_loss against kl_loss on the same fresh student samples: the KL estimate should match
    the exact KL on average, and the two gradients should point the same way (their cosine measures how
    much noise sampling one token per position adds)."""
    from datasets import load_dataset
    from vllm import LLM

    t = time.time()
    log(f"=== setup: vLLM engine for {STUDENT}, student in fp32, teacher {TEACHER} in bf16")
    llm = LLM(STUDENT, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.35, seed=0)
    student = AutoModelForCausalLM.from_pretrained(STUDENT, dtype=torch.float32).cuda()
    student.gradient_checkpointing_enable()
    student.train()  # HF only checkpoints in training mode
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).cuda().eval()
    teacher.requires_grad_(False)
    log(f"loaded in {time.time() - t:.0f}s, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the GPU")

    gsm = load_dataset("openai/gsm8k", "main", split="train").select(range(n_questions))
    messages = [[{"role": "user", "content": r["question"] + "\nPlease reason step by step, "
                  "and put your final answer within \\boxed{}."}] for r in gsm]
    prompts, completions, _ = sample(llm, messages, n=4, max_tokens=1024)
    n_tok = sum(map(len, completions))
    log(f"sampled {len(completions)} answers from the student at temperature 1, {n_tok} tokens")

    def run(fn):  # token-weighted loss and gradient over the batch, like train_step without the optimizer
        student.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        total = 0.0
        for i in range(0, len(prompts), micro_batch):
            p, c = prompts[i:i + micro_batch], completions[i:i + micro_batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = fn(student, teacher, p, c) * (sum(map(len, c)) / n_tok)
            loss.backward()
            total += loss.item()
        log(f"{fn.__name__}: value {total:.5f} nats/token, "
            f"peak GPU (torch) {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        return total, [q.grad.detach().cpu() for q in student.parameters()]

    log("=== check 1/2: value: the sampled estimate vs the exact KL on the same tokens")
    exact, g_exact = run(kl_loss)
    est, g_est = run(sampled_kl_loss)
    rel = abs(est - exact) / exact
    log(f"check 1: exact {exact:.5f}, sampled estimate {est:.5f}, rel diff {rel:.1%}")

    log("=== check 2/2: gradients: cosine between the exact and the sampled-token gradient")
    dot = sum((a * b).sum().item() for a, b in zip(g_exact, g_est))
    n_e = sum((a * a).sum().item() for a in g_exact) ** 0.5
    n_s = sum((b * b).sum().item() for b in g_est) ** 0.5
    cos = dot / (n_e * n_s)
    log(f"check 2: |g_exact| {n_e:.3f}, |g_sampled| {n_s:.3f}, cosine {cos:.3f}")

    log("=== verdict")
    assert rel < 0.15 and cos > 0, "sampled_kl_loss checks failed"
    log("SAMPLED OK")


if __name__ == "__main__":
    {"overfit": overfit, "sync": sync, "sampled": sampled}.get(sys.argv[1], main)(sys.argv[2])
