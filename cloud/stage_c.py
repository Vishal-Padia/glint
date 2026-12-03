import os
import subprocess
import time

import modal
from images import PY, ROOT, prime_rl_image

E0_ROLLOUTS = "/runs/e0/20261201-172357/gen_student_gsm8k.jsonl"

image = (
    prime_rl_image.env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("images")
    .add_local_dir(ROOT / "glint", "/glint/glint")
    .add_local_file(ROOT / "cloud" / "stage_c_checks.py", "/glint/stage_c_checks.py")
    .add_local_file(ROOT / "cloud" / "stage_c_train.py", "/glint/stage_c_train.py")
    .add_local_file(ROOT / "cloud" / "e0_worker.py", "/glint/e0_worker.py")
)
hf_cache = modal.Volume.from_name("glint-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("glint-runs", create_if_missing=True)
app = modal.App("glint-stage-c", image=image)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


@app.function(gpu="H100", timeout=30 * 60, volumes={"/cache": hf_cache, "/runs": runs})
def checks(what: str):
    log("container started; GPU:")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    # Keep vLLM's engine in this process so weight sync passes GPU tensors by reference.
    env = {**os.environ, "PYTHONPATH": "/glint", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    log(f"=== running '{what}' (cloud/stage_c_checks.py) inside the prime-rl venv")
    t = time.time()
    r = subprocess.run([PY, "/glint/stage_c_checks.py", what, E0_ROLLOUTS], cwd="/glint", env=env)
    log(f"=== '{what}' finished in {time.time() - t:.0f}s, exit code {r.returncode}")
    assert r.returncode == 0, "checks failed"


@app.function(gpu="H100", timeout=3 * 60 * 60, volumes={"/cache": hf_cache, "/runs": runs})
def train(steps: int, eval_every: int, eval_n: int, lr: float):
    log("container started; GPU:")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    out = f"/runs/stage_c/{time.strftime('%Y%m%d-%H%M%S')}-{steps}steps-lr{lr:g}"
    env = {**os.environ, "PYTHONPATH": "/glint", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    log(f"=== training run (cloud/stage_c_train.py), output {out} on the glint-runs volume")
    t = time.time()
    r = subprocess.run([PY, "/glint/stage_c_train.py", out, str(steps), str(eval_every), str(eval_n), str(lr)],
                       cwd="/glint", env=env)
    runs.commit()
    log(f"=== training finished in {(time.time() - t) / 60:.1f} min, exit code {r.returncode}")
    assert r.returncode == 0, "training failed"


@app.local_entrypoint()
def main(what: str = "overfit", steps: int = 5, eval_every: int = 5, eval_n: int = 50, lr: float = 2e-6):
    log(f"launching Stage C '{what}' on a Modal H100 (image build first if anything changed)")
    if what == "train":
        train.remote(steps, eval_every, eval_n, lr)
    else:
        checks.remote(what)
    log("done")
