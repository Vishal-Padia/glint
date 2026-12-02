import torch

from glint.kl_kernel import reverse_kl_fused


def kl_loss(student, teacher, prompt_ids: list[list[int]], completion_ids: list[list[int]]) -> torch.Tensor:
    """mean per-token reverse KL over all completion tokens in the batch"""
    dev = next(student.parameters()).device
    seqs = [p + c for p, c in zip(prompt_ids, completion_ids)]
    L = max(map(len, seqs))
    pad = 0 # any id
    ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs], device=dev)
    attn = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs], device=dev)

    # keep mask: positions P-1 .... P+C-2 per sequence
    keep = torch.zeros(len(seqs), L, dtype=torch.bool, device=dev)
    for b, (p, c) in enumerate(zip(prompt_ids, completion_ids)):
        keep[b, len(p) - 1 : len(p) + len(c) - 1] = True

    with torch.no_grad():
        h_t = teacher.model(ids, attention_mask=attn).last_hidden_state[keep]
    h_s = student.model(ids, attention_mask=attn).last_hidden_state[keep].bfloat16()

    W_s = student.lm_head.weight.bfloat16()
    W_t = teacher.lm_head.weight

    return reverse_kl_fused(h_s, W_s, h_t, W_t).mean()

def train_step(student, teacher, optimizer, prompt_ids, completion_ids, micro_batch=16, max_grad_norm=1.0) -> dict:
    """one optimizer step over the whole batch; returns {"kl": ..., "grad_norm": ..., "tokens": ...}"""
    optimizer.zero_grad(set_to_none=True)
    n_total = sum(len(c) for c in completion_ids)
    kl_sum = 0.0
    for i in range(0, len(prompt_ids), micro_batch):
        p = prompt_ids[i:i + micro_batch]
        c = completion_ids[i:i + micro_batch]
        n_mb = sum(len(x) for x in c)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            kl = kl_loss(student, teacher, p, c)
        loss = kl * (n_mb / n_total)
        loss.backward()
        kl_sum += loss.item()

    grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
    optimizer.step()
    return {"kl" : kl_sum, "grad_norm": grad_norm.item(), "tokens": n_total}
