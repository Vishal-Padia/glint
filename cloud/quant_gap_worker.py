import json
import os
import sys
import time

E0 = "/runs/e0/20261201-172357"  # the student's greedy answers from E0
TEACHER, STUDENT = "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def fp8(w):
    """FP8 E4M3 round trip, one scale per output row: the scale maps the row's largest weight to 448"""
    import torch

    s = w.float().abs().amax(1, keepdim=True).clamp(min=1e-12) / 448
    return ((w.float() / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s).to(w.dtype)


def nvfp4(w):
    """NVFP4 round trip: E2M1 values (0, 0.5, 1, 1.5, 2, 3, 4, 6) in blocks of 16 along the input dim,
    each block's scale stored in FP8 E4M3, plus one fp32 scale for the whole tensor"""
    import torch

    o, i = w.shape
    b = w.float().reshape(o, i // 16, 16)
    t = b.abs().amax().clamp(min=1e-12) / (448 * 6)  # so every block scale fits in E4M3
    s = (b.abs().amax(-1, keepdim=True) / 6 / t).clamp(max=448).to(torch.float8_e4m3fn).float() * t
    x = b / s.clamp(min=1e-30)
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=w.device)
    q = grid[torch.bucketize(x.abs(), (grid[1:] + grid[:-1]) / 2)] * x.sign()  # nearest grid value
    return (q * s).reshape(o, i).to(w.dtype)


def quantize_linears(model, quant):
    """round every Linear weight in the transformer blocks through `quant`, in place; embeddings, norms and
    the LM head stay bf16. Returns each layer's relative weight error."""
    import torch

    errs = []
    with torch.no_grad():
        for mod in model.model.layers.modules():
            if isinstance(mod, torch.nn.Linear):
                w = mod.weight
                q = quant(w)
                if not errs:  # quantising is a projection: a second round trip changes (almost) nothing
                    changed = (quant(q) != q).float().mean().item()
                    log(f"{quant.__name__}: check, entries changed by a second round trip: {changed:.2e}")
                    assert changed < 1e-3, f"{quant.__name__} round trip is not idempotent"
                errs.append(((q.float() - w.float()).norm() / w.float().norm()).item())
                w.copy_(q)
    log(f"{quant.__name__}: {len(errs)} Linear layers quantised, relative weight error mean "
        f"{sum(errs) / len(errs):.2%} (min {min(errs):.2%}, max {max(errs):.2%})")
    return errs


def worker(out):
    import torch
    from transformers import AutoModelForCausalLM

    from glint.kl_kernel import reverse_kl_fused

    def load(name):
        return AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval().requires_grad_(False)

    t = time.time()
    log(f"=== setup: student {STUDENT}, teacher {TEACHER} in bf16, plus two quantised copies of the teacher")
    student, teacher = load(STUDENT), load(TEACHER)
    teachers = {"bf16": teacher}
    for name, quant in (("fp8", fp8), ("nvfp4", nvfp4)):
        tq = load(TEACHER)
        quantize_linears(tq, quant)
        teachers[name] = tq
    log(f"loaded in {time.time() - t:.0f}s, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the GPU")

    W_s, W_t = student.lm_head.weight, teacher.lm_head.weight  # all three teachers share the bf16 head
    results = {}
    with torch.no_grad():
        for task in ("gsm8k", "humaneval"):
            rows = [json.loads(l) for l in open(f"{E0}/gen_student_{task}.jsonl")]
            log(f"=== {task}: {len(rows)} student answers")
            sums = {k: 0.0 for k in ("student_bf16", "student_fp8", "student_nvfp4", "bf16_fp8", "bf16_nvfp4",
                                     "top1_fp8", "top1_nvfp4")}
            tokens, t = 0, time.time()
            for r in rows:
                ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device="cuda")
                sl = slice(len(r["prompt_ids"]) - 1, ids.shape[1] - 1)  # positions that predict the answer
                h_s = student.model(ids).last_hidden_state[0, sl].contiguous()
                h = {k: m.model(ids).last_hidden_state[0, sl].contiguous() for k, m in teachers.items()}
                top_bf16 = (h["bf16"] @ W_t.T)[:, :151_665].argmax(-1)
                for k in teachers:
                    sums[f"student_{k}"] += reverse_kl_fused(h_s, W_s, h[k], W_t).sum().item()
                for k in ("fp8", "nvfp4"):
                    # how far the quantised teacher's distribution moved: KL(bf16 teacher || quantised teacher)
                    sums[f"bf16_{k}"] += reverse_kl_fused(h["bf16"], W_t, h[k], W_t).sum().item()
                    sums[f"top1_{k}"] += ((h[k] @ W_t.T)[:, :151_665].argmax(-1) == top_bf16).sum().item()
                tokens += h_s.shape[0]
            results[task] = {k: v / tokens for k, v in sums.items()} | {"tokens": tokens}
            m = results[task]
            log(f"{task}: {tokens} tokens in {time.time() - t:.0f}s")
            for k in ("fp8", "nvfp4"):
                log(f"{task} {k:5s}: KL(bf16 teacher || {k} teacher) {m[f'bf16_{k}']:.5f} nats/token, "
                    f"same top-1 token {m[f'top1_{k}']:.2%}; KL(student || {k} teacher) {m[f'student_{k}']:.5f} "
                    f"vs bf16 teacher {m['student_bf16']:.5f} ({m[f'student_{k}'] - m['student_bf16']:+.5f})")
    os.makedirs(out, exist_ok=True)
    json.dump(results, open(f"{out}/quant_gap.json", "w"), indent=2)
    log(f"results in {out}/quant_gap.json")


if __name__ == "__main__":
    worker(sys.argv[1])
