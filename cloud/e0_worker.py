import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODELS = {
    "student": "Qwen/Qwen2.5-1.5B-Instruct",
    "general": "Qwen/Qwen2.5-7B-Instruct",
    "coder": "Qwen/Qwen2.5-Coder-7B-Instruct",
}
MAX_TOKENS = {"humaneval": 768, "gsm8k": 1024}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


def load_tasks(limit):
    from datasets import load_dataset

    he = load_dataset("openai/openai_humaneval", split="test")
    gsm = load_dataset("openai/gsm8k", "main", split="test")
    if limit:
        he, gsm = he.select(range(limit)), gsm.select(range(limit))
    return {
        "humaneval": [
            {"id": r["task_id"], "prompt": r["prompt"], "test": r["test"], "entry_point": r["entry_point"],
             "user": "Complete the following Python function. Return the whole function in one ```python code block.\n\n"
                     + r["prompt"]}
            for r in he
        ],
        "gsm8k": [
            {"id": str(i), "answer": r["answer"].split("####")[-1].strip(),
             "user": r["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}
            for i, r in enumerate(gsm)
        ],
    }


# ---------- grading ----------

def grade_humaneval(item, text):
    blocks = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = blocks[0] if blocks else text
    # The prompt carries the imports and a stub; a full function in `code` redefines the stub.
    program = item["prompt"] + ("\n" + code if "def " in code else code)
    program += "\n\n" + item["test"] + f"\ncheck({item['entry_point']})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(program)
    try:
        r = subprocess.run([sys.executable, f.name], capture_output=True, timeout=15)
        return r.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _num(s):
    s = s.replace(",", "").replace("$", "").replace("\\%", "").replace("%", "").replace("\\!", "").strip()
    s = re.sub(r"\\text\{.*?\}", "", s).strip()
    try:
        return float(s)
    except ValueError:
        return None


def grade_gsm8k(item, text):
    boxed = re.findall(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", text)
    pred = _num(boxed[-1]) if boxed else None
    if pred is None:  # fall back to the last number in the text
        nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
        pred = _num(nums[-1]) if nums else None
    return pred is not None and abs(pred - float(item["answer"].replace(",", ""))) < 1e-6


GRADERS = {"humaneval": grade_humaneval, "gsm8k": grade_gsm8k}


# ---------- stages ----------

def gen(model_key, limit, out):
    from vllm import LLM, SamplingParams

    tasks = load_tasks(limit)
    log(f"gen {model_key}: loading {MODELS[model_key]} in vLLM")
    llm = LLM(MODELS[model_key], dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
    for task, items in tasks.items():
        t = time.time()
        params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS[task])
        outs = llm.chat([[{"role": "user", "content": it["user"]}] for it in items], params, use_tqdm=False)
        with ThreadPoolExecutor(16) as pool:
            correct = list(pool.map(lambda io: GRADERS[task](io[0], io[1].outputs[0].text), zip(items, outs)))
        rows = [
            {"id": it["id"], "correct": c, "text": o.outputs[0].text, "finish": o.outputs[0].finish_reason,
             "prompt_ids": list(o.prompt_token_ids), "completion_ids": list(o.outputs[0].token_ids)}
            for it, o, c in zip(items, outs, correct)
        ]
        path = Path(out) / f"gen_{model_key}_{task}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        acc = sum(correct) / len(correct)
        truncated = sum(r["finish"] == "length" for r in rows)
        log(f"gen {model_key} {task}: {acc:.1%} ({sum(correct)}/{len(correct)}), {truncated} hit max_tokens, "
            f"{time.time() - t:.0f}s")


def kl(out):
    import torch
    from transformers import AutoModelForCausalLM

    from glint.kl_kernel import reverse_kl_fused

    def load(key):
        log(f"kl: loading {MODELS[key]} in transformers")
        return AutoModelForCausalLM.from_pretrained(MODELS[key], dtype=torch.bfloat16).cuda().eval()

    student = load("student")
    teachers = {k: load(k) for k in ("coder", "general")}

    def final_hidden(model, ids):  # after the final RMSNorm: what the LM head sees
        return model.model(ids).last_hidden_state[0]

    results = {}
    with torch.no_grad():
        for task in ("humaneval", "gsm8k"):
            rows = [json.loads(l) for l in (Path(out) / f"gen_student_{task}.jsonl").read_text().splitlines()]
            sums, tokens = {k: 0.0 for k in teachers}, 0
            seq_means = {k: [] for k in teachers}
            for n, r in enumerate(rows):
                ids = torch.tensor([r["prompt_ids"] + r["completion_ids"]], device="cuda")
                p = len(r["prompt_ids"])
                # Hidden state at position i predicts token i+1: score the positions that produced the completion.
                sl = slice(p - 1, ids.shape[1] - 1)
                h_s = final_hidden(student, ids)[sl].contiguous()
                if n == 0 and task == "humaneval":  # check the hidden state really is post-norm
                    ref = student(ids).logits[0, sl].float()
                    got = (h_s @ student.lm_head.weight.T).float()
                    log(f"kl: post-norm check, max |logit diff| {(ref - got).abs().max().item():.3f}")
                for k, tm in teachers.items():
                    h_t = final_hidden(tm, ids)[sl].contiguous()
                    k_tok = reverse_kl_fused(h_s, student.lm_head.weight, h_t, tm.lm_head.weight)
                    sums[k] += k_tok.sum().item()
                    seq_means[k].append(k_tok.mean().item())
                tokens += h_s.shape[0]
            results[task] = {
                k: {"per_token": sums[k] / tokens, "per_sequence": sum(v) / len(v)} for k, v in seq_means.items()
            }
            results[task]["tokens"] = tokens
            for k in teachers:
                log(f"kl {task}: KL(student || {k}) per token {results[task][k]['per_token']:.4f} nats, "
                    f"mean over sequences {results[task][k]['per_sequence']:.4f} ({tokens} tokens, {len(rows)} seqs)")
    (Path(out) / "kl.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gen", "kl"])
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gen(a.model, a.limit, a.out) if a.stage == "gen" else kl(a.out)
