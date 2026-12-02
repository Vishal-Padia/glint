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


@app.local_entrypoint()
def main(what: str = "overfit"):
    log(f"launching Stage C '{what}' on a Modal H100 (image build first if anything changed)")
    checks.remote(what)
    log("done")
