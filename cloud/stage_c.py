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
    .add_local_file(ROOT / "cloud" / "stage_c_warmstart.py", "/glint/stage_c_warmstart.py")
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
def train(steps: int, eval_every: int, eval_n: int, lr: float, warmstart: bool, mode: str):
    log("container started; GPU:")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    out = (f"/runs/stage_c/{time.strftime('%Y%m%d-%H%M%S')}-{'warm-' if warmstart else ''}"
           f"{'' if mode == 'math' else mode + '-'}{steps}steps-lr{lr:g}")
    env = {**os.environ, "PYTHONPATH": "/glint", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    log(f"output {out} on the glint-runs volume")

    def run(name, *args):
        # One process per stage: vLLM doesn't reliably free the GPU in-process.
        log(f"=== {name}")
        t = time.time()
        r = subprocess.run([PY, *args], cwd="/glint", env=env)
        runs.commit()
        log(f"=== {name} finished in {(time.time() - t) / 60:.1f} min, exit code {r.returncode}")
        assert r.returncode == 0, f"{name} failed"

    init = []
    if warmstart:
        run("warm-start 1/2: teacher answers unused GSM8K train questions", "/glint/stage_c_warmstart.py", "gen", out)
        run("warm-start 2/2: SFT the student on the correct ones", "/glint/stage_c_warmstart.py", "sft", out)
        init = ["--init", f"{out}/warm"]
    run("on-policy training (cloud/stage_c_train.py)", "/glint/stage_c_train.py",
        out, str(steps), str(eval_every), str(eval_n), str(lr), "--mode", mode, *init)


@app.local_entrypoint()
def main(what: str = "overfit", steps: int = 5, eval_every: int = 5, eval_n: int = 50, lr: float = 2e-6,
         warmstart: bool = False, mode: str = "math"):
    log(f"launching Stage C '{what}' on Modal (image build first if anything changed)")
    if what == "train":
        # Two 7B teachers + training + vLLM is ~91 GiB: the mix modes need an H200 (141 GB).
        gpu = "H100" if mode == "math" else "H200"
        log(f"mode {mode} on an {gpu}")
        train.with_options(gpu=gpu).remote(steps, eval_every, eval_n, lr, warmstart, mode)
    else:
        checks.remote(what)
    log("done")
