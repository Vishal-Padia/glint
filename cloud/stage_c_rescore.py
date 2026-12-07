import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM
from vllm import LLM, SamplingParams

from e0_worker import grade_gsm8k
from glint.distill import kl_loss
from stage_c_train import MAX_TOKENS, STUDENT, SUFFIX, TEACHER, VLLM_GIB, log

# Every saved student, scored on the same GPU type with the same eval as stage_c_train's final eval:
# greedy answers on the full GSM8K test set, accuracy, and the exact reverse KL to the bf16 teacher.
RUNS = {
    "untrained": STUDENT,
    "bf16 teacher 1": "/runs/stage_c/20261206-085733-200steps-lr5e-06/student",
    "bf16 teacher 2": "/runs/stage_c/20261206-085902-200steps-lr5e-06/student",
    "nvfp4 teacher 1": "/runs/stage_c/20261207-062425-nvfp4-200steps-lr5e-06/student",
    "nvfp4 teacher 2": "/runs/stage_c/20261207-062513-nvfp4-200steps-lr5e-06/student",
    "sampled loss 1": "/runs/stage_c/20261207-051010-sampled-200steps-lr5e-06/student",
    "sampled loss 2": "/runs/stage_c/20261207-051055-sampled-200steps-lr5e-06/student",
}


def score(name, out):
    path = RUNS[name]
    rows = list(load_dataset("openai/gsm8k", "main", split="test"))
    t = time.time()
    util = VLLM_GIB / (torch.cuda.mem_get_info()[1] / 2**30)
    llm = LLM(path, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=util, seed=0)
    msgs = [[{"role": "user", "content": r["question"] + SUFFIX}] for r in rows]
    outs = llm.chat(msgs, SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS), use_tqdm=False)
    texts = [o.outputs[0].text for o in outs]
    items = [{"answer": r["answer"].split("####")[-1].strip()} for r in rows]
    with ThreadPoolExecutor(16) as pool:
        acc = sum(pool.map(grade_gsm8k, items, texts)) / len(texts)

    student = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    teacher = AutoModelForCausalLM.from_pretrained(TEACHER, dtype=torch.bfloat16).cuda().eval()
    pairs = [(list(o.prompt_token_ids), list(o.outputs[0].token_ids)) for o in outs if o.outputs[0].token_ids]
    kl_sum, n_tok = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(pairs), 16):
            p, c = zip(*pairs[i:i + 16])
            kl_sum += kl_loss(student, teacher, list(p), list(c), per_token=True).float().sum().item()
            n_tok += sum(map(len, c))
    m = {"name": name, "path": path, "acc": acc, "kl": kl_sum / n_tok, "mean_len": n_tok / len(pairs),
         "truncated": sum(o.outputs[0].finish_reason == "length" for o in outs)}
    with open(out, "a") as f:
        f.write(json.dumps(m) + "\n")
    log(f"{name:16s} acc {acc:.1%}  KL to bf16 teacher {m['kl']:.4f}  mean len {m['mean_len']:.0f}  "
        f"{m['truncated']} truncated  ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    if sys.argv[1] == "all":  # one process per student: vLLM doesn't reliably free the GPU in-process
        import subprocess

        for name in RUNS:
            log(f"=== {name}")
            subprocess.run([sys.executable, __file__, name, sys.argv[2]], check=True)
    else:
        score(sys.argv[1], sys.argv[2])
