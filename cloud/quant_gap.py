import os
import subprocess
import time

import modal
from images import PY, ROOT, prime_rl_image

image = (
    prime_rl_image.env({"HF_HOME": "/cache/hf", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("images")
    .add_local_dir(ROOT / "glint", "/glint/glint")
    .add_local_file(ROOT / "cloud" / "quant_gap_worker.py", "/glint/quant_gap_worker.py")
)
hf_cache = modal.Volume.from_name("glint-hf-cache", create_if_missing=True)
runs = modal.Volume.from_name("glint-runs", create_if_missing=True)
app = modal.App("glint-quant-gap", image=image)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S', time.gmtime())} UTC] {msg}", flush=True)


@app.function(gpu="H100", timeout=60 * 60, volumes={"/cache": hf_cache, "/runs": runs})
def gap():
    log("container started; GPU:")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    out = f"/runs/quant_gap/{time.strftime('%Y%m%d-%H%M%S')}"
    env = {**os.environ, "PYTHONPATH": "/glint"}
    r = subprocess.run([PY, "/glint/quant_gap_worker.py", out], cwd="/glint", env=env)
    runs.commit()
    assert r.returncode == 0, "quant_gap worker failed"


@app.local_entrypoint()
def main():
    log("launching the quantised-teacher gap measurement on a Modal H100")
    gap.remote()
    log("done")

