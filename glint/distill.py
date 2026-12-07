import time

import torch

from glint.kl_kernel import reverse_kl_fused


def _pack(student, prompt_ids, completion_ids):
    """right-padded ids, attention mask, and the keep mask of positions that predict a completion token"""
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
    return ids, attn, keep


def kl_loss(student, teacher, prompt_ids: list[list[int]], completion_ids: list[list[int]], per_token=False) -> torch.Tensor:
    """mean per-token reverse KL over all completion tokens in the batch (per_token: the unreduced
    values, sequence after sequence)"""
    ids, attn, keep = _pack(student, prompt_ids, completion_ids)
    with torch.no_grad():
        h_t = teacher.model(ids, attention_mask=attn).last_hidden_state[keep]
    h_s = student.model(ids, attention_mask=attn).last_hidden_state[keep].bfloat16()

    W_s = student.lm_head.weight.bfloat16()
    W_t = teacher.lm_head.weight

    k = reverse_kl_fused(h_s, W_s, h_t, W_t)
    return k if per_token else k.mean()

def sampled_kl_loss(student, teacher, prompt_ids: list[list[int]], completion_ids: list[list[int]]) -> torch.Tensor:
    """the sampled-token estimate of the same reverse KL (prime-rl's opd): only the token the student wrote
    at each position is scored. Its value is the estimated KL per token; its gradient is the policy gradient
    with per-token reward log q(y) - log p(y)."""
    ids, attn, keep = _pack(student, prompt_ids, completion_ids)
    y = ids[:, 1:][keep[:, :-1]]  # the sampled tokens, one per kept position (as in sft_loss)
    V = 151_665  # real tokens only, like the kernel: the heads' padding rows would take probability mass

    def logprob(model, h):  # log-probability of y: needs the full logits for the softmax's normaliser
        logits = torch.nn.functional.linear(h, model.lm_head.weight[:V]).float()
        return -torch.nn.functional.cross_entropy(logits, y, reduction="none")

    with torch.no_grad():
        log_q = logprob(teacher, teacher.model(ids, attention_mask=attn).last_hidden_state[keep])
    log_p = logprob(student, student.model(ids, attention_mask=attn).last_hidden_state[keep])
    d = (log_p - log_q).detach()  # minus the per-token reward
    # value: mean(d), the KL estimate; gradient: mean(d * grad log_p), because (log_p - log_p.detach()) is 0
    # but its gradient is grad log_p
    return (d * (log_p - log_p.detach()) + d).mean()


def sft_loss(student, prompt_ids: list[list[int]], completion_ids: list[list[int]]) -> torch.Tensor:
    """mean cross-entropy of the given completion tokens under the student (teacher forcing, no teacher model)"""
    ids, attn, keep = _pack(student, prompt_ids, completion_ids)
    h = student.model(ids, attention_mask=attn).last_hidden_state[keep]
    # the hidden state at position i predicts token i+1: shift the ids left under the same mask
    targets = ids[:, 1:][keep[:, :-1]]
    return torch.nn.functional.cross_entropy(student.lm_head(h).float(), targets)

def train_step(student, teacher, optimizer, prompt_ids, completion_ids, micro_batch=16, max_grad_norm=1.0,
               kl_fn=kl_loss) -> dict:
    """one optimizer step over the whole batch; returns {"kl": ..., "grad_norm": ..., "tokens": ...}.
    teacher is one model, a list with one teacher per sequence (domain routing), or None for SFT on the
    completions themselves (then it reports "ce" instead of "kl").
    kl_fn is kl_loss (exact, full vocabulary) or sampled_kl_loss (sampled token)."""
    teachers = teacher if isinstance(teacher, list) else [teacher] * len(prompt_ids)
    optimizer.zero_grad(set_to_none=True)
    n_total = sum(len(c) for c in completion_ids)
    kl_sum = 0.0
    # kl_loss scores a micro-batch against one teacher, so micro-batches never mix teachers
    for t in dict.fromkeys(teachers):
        idx = [i for i, x in enumerate(teachers) if x is t]
        for j in range(0, len(idx), micro_batch):
            p = [prompt_ids[i] for i in idx[j:j + micro_batch]]
            c = [completion_ids[i] for i in idx[j:j + micro_batch]]
            n_mb = sum(len(x) for x in c)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kl = kl_fn(student, t, p, c) if t is not None else sft_loss(student, p, c)
            loss = kl * (n_mb / n_total)
            loss.backward()
            kl_sum += loss.item()

    grad_norm = torch.nn.utils.clip_grad_norm_(student.parameters(), max_grad_norm)
    optimizer.step()
    return {"kl" if teachers[0] is not None else "ce": kl_sum, "grad_norm": grad_norm.item(), "tokens": n_total}


def sample(llm, messages, n=4, max_tokens=1024):
    """n completions per chat prompt from the current student; flat lists ready for train_step"""
    from vllm import SamplingParams

    params = SamplingParams(n=n, temperature=1.0, top_p=0.99, max_tokens=max_tokens)
    prompt_ids, completion_ids, texts = [], [], []
    for out in llm.chat(messages, params, use_tqdm=False):
        for c in out.outputs:
            if len(c.token_ids) == 0:  # an instant EOS has no tokens to score
                continue
            prompt_ids.append(list(out.prompt_token_ids))
            completion_ids.append(list(c.token_ids))
            texts.append(c.text)
    return prompt_ids, completion_ids, texts


def sync_weights(student, llm):
    """copy the student's fp32 master weights into vLLM as bf16, one tensor at a time"""
    weights = ((name, p.detach().bfloat16()) for name, p in student.named_parameters())
    llm.collective_rpc("reload_weights", kwargs={"weights_iterator": weights})
    llm.reset_prefix_cache()  # cached KV was computed by the old weights


def train(student, llm, optimizer, batches, evaluate, eval_every=20, n=4, max_tokens=1024, log=print, kl_fn=kl_loss,
          micro_batch=16):
    """the on-policy loop: sample from the current student, train on it, sync, repeat; evaluate every eval_every steps.
    each batch is a list of (teacher, messages) groups: every completion is scored by its group's teacher."""
    log({"step": 0, **evaluate()})
    for step, groups in enumerate(batches, 1):
        t0 = time.time()
        prompt_ids, completion_ids, teachers = [], [], []
        for teacher, messages in groups:
            p, c, _ = sample(llm, messages, n, max_tokens)
            prompt_ids += p
            completion_ids += c
            teachers += [teacher] * len(c)
        t1 = time.time()
        out = train_step(student, teachers, optimizer, prompt_ids, completion_ids, micro_batch, kl_fn=kl_fn)
        t2 = time.time()
        sync_weights(student, llm)
        t3 = time.time()
        lens = [len(c) for c in completion_ids]
        log({"step": step, **out, "completions": len(lens), "mean_len": sum(lens) / len(lens),
             "truncated": sum(l >= max_tokens for l in lens),
             "t_sample": t1 - t0, "t_train": t2 - t1, "t_sync": t3 - t2})
        if step % eval_every == 0:
            log({"step": step, **evaluate()})
