import torch

from glint.kl_kernel import reverse_kl_fused


def kl_loss(student, teacher, prompt_ids, completion_ids):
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
    h_s = student.model(ids, attention_mask=attn).last_hidden_state[keep]

    W_s = student.lm_head.weight
    W_t = teacher.lm_head.weight

    return reverse_kl_fused(h_s, W_s, h_t, W_t).mean()
