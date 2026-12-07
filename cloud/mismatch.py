import os
import subprocess
import time

import modal
from images import PY, ROOT, prime_rl_image

image = (
    prime_rl_image.env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("images")
    .add_local_dir(ROOT / "glint", "/glint/glint")
    .add_local_file(ROOT / "cloud" / "mismatch_worker.py", "/glint/mismatch_worker.py")
)
hf_cache = modal.Volume.from_name("glint-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("glint-runs", create_if_missing=True)
app = modal.App("glint-mismatch", image=image)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


@app.function(gpu="H100", timeout=60 * 60, volumes={"/cache": hf_cache, "/runs": runs})
def mismatch():
    log("container started; GPU:")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    out = f"/runs/mismatch/{time.strftime('%Y%m%d-%H%M%S')}"
    env = {**os.environ, "PYTHONPATH": "/glint", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}

    def step(name, *args):  # one process per vLLM engine: vLLM doesn't reliably free the GPU in-process
        log(f"=== {name}")
        r = subprocess.run([PY, "/glint/mismatch_worker.py", out, *args], cwd="/glint", env=env)
        runs.commit()
        assert r.returncode == 0, f"{name} failed"

    step("sample with vLLM's default bf16 head", "bf16")
    step("sample with vLLM's fp32 head (hf_overrides head_dtype=float32)", "fp32")
    step("score the same tokens in the trainer, bf16 and fp32 logits")
    log(f"results in {out}/mismatch.json")


@app.local_entrypoint()
def main():
    log("launching the FP32 LM head mismatch measurement on a Modal H100")
    mismatch.remote()
    log("done")
