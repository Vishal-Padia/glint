import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM, SamplingParams

from e0_worker import grade_gsm8k, grade_humaneval, load_tasks
from quant_gap_worker import fp8, nvfp4, quantize_linears
from glint.distill import kl_loss, sampled_kl_loss, train

STUDENT, TEACHER, CODER = "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-Coder-7B-Instruct"
SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
CODE_PREFIX = "Complete the following Python function. Return the whole function in one ```python code block.\n\n"
PROMPTS_PER_STEP, N, MAX_TOKENS, CODE_MAX_TOKENS = 32, 4, 1024, 768
VLLM_GIB = 28  # the student's vLLM engine: weights + KV cache, the same on an H100 or an H200
# math: GSM8K only, general teacher (the earlier runs). The mix modes split each step between GSM8K and MBPP;
# mix-general sends both to the general teacher (the control), mix-routed sends MBPP to the coder.
MODES = ("math", "mix-general", "mix-routed")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def mbpp_stub(r):
    """an MBPP problem in HumanEval's shape: the reference code's imports, the tested function's signature,
    and the task (plus the first test as a >>> example) as its docstring. None if no signature is found."""
    code, test = r["code"].replace("\r\n", "\n"), r["test_list"][0]
    defs = re.findall(r"^def (\w+)\s*\(([^)]*)\)\s*:", code, re.M)
    tested = [d for d in defs if re.search(rf"\b{d[0]}\s*\(", test)]
    if not tested:
        return None
    name, args = tested[0]
    imports = "".join(l + "\n" for l in code.splitlines() if re.match(r"(import |from \S+ import )", l))
    doc = r["text"].strip()
    m = re.fullmatch(rf"assert ({name}\(.*\)) == (.+)", test.strip())
    if m:
        doc += f"\n    >>> {m[1]}\n    {m[2]}"
    return f"{imports}{chr(10) if imports else ''}def {name}({args}):\n    \"\"\" {doc}\n    \"\"\"\n"


def main(out, steps, eval_every, eval_n, lr, init, mode, prompts, loss, teacher_quant):
    Path(out).mkdir(parents=True, exist_ok=True)
    metrics = open(Path(out) / "metrics.jsonl", "a")
    mixed = mode != "math"
    assert teacher_quant == "none" or mode == "math", "a quantised teacher is only wired up for math"
    log(f"output: {out}; mode {mode}, {loss} KL loss, teacher weights {teacher_quant}, {prompts} prompts, {steps} steps x {PROMPTS_PER_STEP} prompts x {N} answers, lr {lr}, "
        f"eval every {eval_every} steps on {eval_n} GSM8K test questions{' + all of HumanEval' if mixed else ''}")

    log("=== setup: GSM8K train (shuffled, seed 0) and test" + (", MBPP (all splits, shuffled), HumanEval" if mixed else ""))
    all_test = list(load_dataset("openai/gsm8k", "main", split="test"))
    if prompts == "gsm8k":
        train_rows = list(load_dataset("openai/gsm8k", "main", split="train"))
    else:
        # MetaMathQA's GSM_Rephrased: rewrites of GSM8K *train* questions, so many more distinct prompts in
        # the same style. On-policy distillation needs no reference answers, only prompts.
        meta = load_dataset("meta-math/MetaMathQA", split="train").filter(lambda r: r["type"] == "GSM_Rephrased")
        train_rows = [{"question": q} for q in dict.fromkeys(meta["query"])]
        # the leak check only means something if originals match GSM8K text at all: count train matches too
        test_qs = {r["question"].strip() for r in all_test}
        train_qs = {r["question"].strip() for r in load_dataset("openai/gsm8k", "main", split="train")}
        origs = [q.strip() for q in meta["original_question"]]
        leaks, from_train = sum(q in test_qs for q in origs), sum(q in train_qs for q in origs)
        log(f"MetaMathQA GSM_Rephrased: {len(meta)} rows, {len(train_rows)} distinct questions; originals: "
            f"{from_train} match a GSM8K train question, {leaks} a test question (must be 0)")
        assert leaks == 0
    random.Random(0).shuffle(train_rows)
    test_rows = all_test[:eval_n]
    n_math = PROMPTS_PER_STEP // 2 if mixed else PROMPTS_PER_STEP
    assert steps * n_math <= len(train_rows), f"{steps * n_math} prompts needed, GSM8K train has {len(train_rows)}"
    if mixed:
        mbpp = [r for split in ("train", "validation", "test", "prompt")
                for r in load_dataset("google-research-datasets/mbpp", "full", split=split)]
        stubs = [mbpp_stub(r) for r in mbpp]
        mbpp = [st for st in stubs if st]
        log(f"MBPP as HumanEval-style stubs: {len(mbpp)}/{len(stubs)} have a signature; example prompt:\n{mbpp[0]}")
        random.Random(0).shuffle(mbpp)
        humaneval = load_tasks(0)["humaneval"]
        log(f"{len(mbpp)} MBPP problems, cycled: {steps * (PROMPTS_PER_STEP - n_math) / len(mbpp):.1f} passes; "
            f"{len(humaneval)} HumanEval problems")
    log(f"{len(train_rows)} {prompts} train questions ({steps * n_math} used), {len(test_rows)} test questions")

    t = time.time()
    util = VLLM_GIB / (torch.cuda.mem_get_info()[1] / 2**30)
    log(f"=== setup: vLLM engine for {init}, in-process, {VLLM_GIB} GiB (gpu_memory_utilization={util:.2f})")
    llm = LLM(init, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=util, seed=0)
    log(f"vLLM up in {time.time() - t:.0f}s, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the GPU")

    t = time.time()
    names = (TEACHER, CODER) if mixed else (TEACHER,)
    log(f"=== setup: student {init} in fp32 (master weights), teachers {', '.join(names)} in bf16 (frozen)")
    student = AutoModelForCausalLM.from_pretrained(init, dtype=torch.float32).cuda()
    student.gradient_checkpointing_enable()
    student.train()  # HF only checkpoints in training mode
    teachers = {}
    for name in names:
        teachers[name] = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        teachers[name].requires_grad_(False)
    general, coder = teachers[TEACHER], teachers.get(CODER)
    train_teacher = general
    if teacher_quant != "none":
        # a second, quantised copy grades the training samples; the bf16 one stays for eval, so the held-out
        # KL always measures distance to the real teacher
        train_teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).cuda().eval()
        train_teacher.requires_grad_(False)
        quantize_linears(train_teacher, {"fp8": fp8, "nvfp4": nvfp4}[teacher_quant])
    code_teacher = coder if mode == "mix-routed" else general
    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.0)
    log(f"loaded in {time.time() - t:.0f}s, {torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB free on the GPU")

    def chat(rows):
        return [[{"role": "user", "content": r["question"] + SUFFIX}] for r in rows]

    def items(rows):
        return [{"answer": r["answer"].split("####")[-1].strip()} for r in rows]

    def mbpp_chat(stubs):  # the same instruction E0 gives for HumanEval
        return [[{"role": "user", "content": CODE_PREFIX + st}] for st in stubs]

    n_evals = {"gsm8k": 0, "humaneval": 0}

    def score(name, msgs, its, grade, teacher, max_tokens):
        # Greedy answers from the current student (vLLM holds its synced weights), graded like E0,
        # then the exact reverse KL to `teacher` on those answers, token-weighted.
        log(f"eval {name}: greedy answers on {len(msgs)} test problems")
        t = time.time()
        outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=max_tokens), use_tqdm=False)
        texts = [o.outputs[0].text for o in outs]
        # keep the answers so a number that moves can be explained by reading them; one line per eval
        with open(Path(out) / f"answers_{name}.jsonl", "a") as f:
            f.write(json.dumps({"eval": n_evals[name], "texts": texts}) + "\n")
        n_evals[name] += 1
        with ThreadPoolExecutor(16) as pool:  # HumanEval grading runs each program in a subprocess
            acc = sum(pool.map(grade, its, texts)) / len(texts)
        pairs = [(list(o.prompt_token_ids), list(o.outputs[0].token_ids)) for o in outs if o.outputs[0].token_ids]
        student.eval()
        kl_sum, seq_kls = 0.0, []  # per answer too: the token-weighted KL moves when the mix of tokens changes
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(pairs), 16):
                p, c = zip(*pairs[i:i + 16])
                k = kl_loss(student, teacher, list(p), list(c), per_token=True).float()
                seq_kls += [x.mean().item() for x in k.split([len(x) for x in c])]
                kl_sum += k.sum().item()
        student.train()
        lens = [len(c) for _, c in pairs]
        return {f"{name}_acc": acc, f"{name}_kl": kl_sum / sum(lens), f"{name}_kl_seq": sum(seq_kls) / len(seq_kls),
                f"{name}_mean_len": sum(lens) / len(lens),
                f"{name}_truncated": sum(o.outputs[0].finish_reason == "length" for o in outs),
                f"{name}_t": time.time() - t}

    def evaluate(gsm_rows=test_rows):
        # Code KL is always against the coder, so both mix runs are measured against the same target.
        m = score("gsm8k", chat(gsm_rows), items(gsm_rows), grade_gsm8k, general, MAX_TOKENS)
        if mixed:
            m |= score("humaneval", [[{"role": "user", "content": it["user"]}] for it in humaneval], humaneval,
                       grade_humaneval, coder, CODE_MAX_TOKENS)
        return m

    def record(m):
        metrics.write(json.dumps(m) + "\n")
        metrics.flush()
        if "gsm8k_acc" in m:
            for name in ("gsm8k", "humaneval"):
                if f"{name}_acc" in m:
                    log(f"=== eval @ step {m['step']}: {name} acc {m[f'{name}_acc']:.1%}, held-out KL "
                        f"{m[f'{name}_kl']:.4f} nats/token ({m[f'{name}_kl_seq']:.4f} per answer), mean len {m[f'{name}_mean_len']:.0f}, "
                        f"{m[f'{name}_truncated']} truncated, {m[f'{name}_t']:.0f}s")
        else:
            log(f"step {m['step']:3d}/{steps}  kl {m['kl']:.4f}  grad_norm {m['grad_norm']:.3f}  "
                f"{m['completions']} answers, mean len {m['mean_len']:.0f}, {m['truncated']} truncated  "
                f"sample {m['t_sample']:.1f}s train {m['t_train']:.1f}s sync {m['t_sync']:.2f}s  "
                f"peak GPU (torch) {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    def batch(i):
        groups = [(train_teacher, chat(train_rows[i * n_math:(i + 1) * n_math]))]
        if mixed:
            n_code = PROMPTS_PER_STEP - n_math
            groups.append((code_teacher, mbpp_chat([mbpp[(i * n_code + k) % len(mbpp)] for k in range(n_code)])))
        return groups

    log("=== training (step 0 = eval before any update)")
    t = time.time()
    train(student, llm, optimizer, (batch(i) for i in range(steps)), evaluate, eval_every, N, MAX_TOKENS, log=record,
          kl_fn=kl_loss if loss == "exact" else sampled_kl_loss,  # the eval KL is always the exact one
          micro_batch=16 if loss == "exact" else 4)  # sampled builds full fp32 logits: 8 ran out of memory at step 125-160
    log(f"=== done: {steps} steps in {(time.time() - t) / 60:.1f} min; metrics in {out}/metrics.jsonl")

    log(f"=== final eval on the full GSM8K test set ({len(all_test)} questions; E0 student baseline: 74.8%, KL 0.115)"
        + ("; E0 HumanEval: 54.9%" if mixed else ""))
    final = evaluate(all_test)
    record({"step": steps, "final_full_test": True, **final})

    t = time.time()
    log(f"=== saving the student in bf16 to {out}/student")
    student.to(torch.bfloat16).save_pretrained(Path(out) / "student")
    AutoTokenizer.from_pretrained(STUDENT).save_pretrained(Path(out) / "student")
    log(f"saved in {time.time() - t:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for a, typ in (("out", str), ("steps", int), ("eval_every", int), ("eval_n", int), ("lr", float)):
        ap.add_argument(a, type=typ)
    ap.add_argument("--init", default=STUDENT)
    ap.add_argument("--mode", choices=MODES, default="math")
    ap.add_argument("--prompts", choices=("gsm8k", "metamath"), default="gsm8k")
    ap.add_argument("--loss", choices=("exact", "sampled"), default="exact")
    ap.add_argument("--teacher-quant", choices=("none", "fp8", "nvfp4"), default="none")
    a = ap.parse_args()
    main(a.out, a.steps, a.eval_every, a.eval_n, a.lr, a.init, a.mode, a.prompts, a.loss, a.teacher_quant)
