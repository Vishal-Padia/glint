import json
import os
import subprocess
import time

import modal
from images import PY, ROOT, prime_rl_image

image = (
    prime_rl_image.env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("images")
    .add_local_dir(ROOT / "glint", "/glint/glint")
    .add_local_file(ROOT / "cloud" / "e0_worker.py", "/glint/e0_worker.py")
)
hf_cache = modal.Volume.from_name("glint-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("glint-runs", create_if_missing=True)
app = modal.App("glint-e0-baselines", image=image)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


@app.function(gpu="H100", timeout=90 * 60, volumes={"/cache": hf_cache, "/runs": runs})
def baselines(limit: int = 0):
    out = f"/runs/e0/{time.strftime('%Y%m%d-%H%M%S')}{'-smoke' if limit else ''}"
    os.makedirs(out, exist_ok=True)
    log(f"output dir: {out} (Modal volume glint-runs), limit={limit or 'full'}")
    env = {**os.environ, "PYTHONPATH": "/glint", "PATH": f"/prime-rl/.venv/bin:{os.environ['PATH']}"}

    def step(name, *args):
        log(f"=== {name}")
        t = time.time()
        r = subprocess.run([PY, "/glint/e0_worker.py", *args, "--out", out], cwd="/glint", env=env)
        log(f"=== {name} done in {(time.time() - t) / 60:.1f} min, exit {r.returncode}")
        hf_cache.commit()
        runs.commit()
        assert r.returncode == 0, f"{name} failed"

    # One process per model: vLLM doesn't reliably free the GPU in-process.
    for key in ("student", "general", "coder"):
        step(f"generate + grade: {key}", "gen", "--model", key, "--limit", str(limit))
    step("exact reverse KL on student rollouts (fused kernel)", "kl")

    log("=== summary")
    for task in ("humaneval", "gsm8k"):
        for key in ("student", "general", "coder"):
            rows = [json.loads(l) for l in open(f"{out}/gen_{key}_{task}.jsonl")]
            log(f"{task:9s} {key:8s} {sum(r['correct'] for r in rows) / len(rows):6.1%}  ({len(rows)} problems)")
    kl = json.load(open(f"{out}/kl.json"))
    for task in ("humaneval", "gsm8k"):
        log(f"KL per token on student's {task} rollouts: vs coder {kl[task]['coder']['per_token']:.4f}, "
            f"vs general {kl[task]['general']['per_token']:.4f}  ({kl[task]['tokens']} tokens)")
    log("E0 DONE")


@app.local_entrypoint()
def main(limit: int = 0):
    log(f"launching E0 baselines on a Modal H100 (limit={limit or 'full'})")
    baselines.remote(limit)
    log("finished")
