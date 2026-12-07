import argparse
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
    .add_local_file(ROOT / "cloud" / "quant_gap_worker.py", "/glint/quant_gap_worker.py")
    .add_local_file(ROOT / "cloud" / "stage_c_rescore.py", "/glint/stage_c_rescore.py")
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


@app.function(gpu="H100", timeout=5 * 60 * 60, volumes={"/cache": hf_cache, "/runs": runs})
def train(steps: int, eval_every: int, eval_n: int, lr: float, warmstart: bool, mode: str, prompts: str = "gsm8k",
          loss: str = "exact", teacher_quant: str = "none"):
    log("container started; GPU:")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    out = (f"/runs/stage_c/{time.strftime('%Y%m%d-%H%M%S')}-{'warm-' if warmstart else ''}"
           f"{'' if mode == 'math' else mode + '-'}{'' if prompts == 'gsm8k' else prompts + '-'}{'' if loss == 'exact' else loss + '-'}{'' if teacher_quant == 'none' else teacher_quant + '-'}{steps}steps-lr{lr:g}")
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
        out, str(steps), str(eval_every), str(eval_n), str(lr), "--mode", mode, "--prompts", prompts, "--loss", loss, "--teacher-quant", teacher_quant, *init)


@app.function(gpu="H100", timeout=60 * 60, volumes={"/cache": hf_cache, "/runs": runs})
def rescore():
    # Every saved student on one GPU type: greedy eval answers differ slightly between an H100 and an H200.
    log("container started; GPU:")
    subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], check=True)
    out = f"/runs/stage_c/rescore-{time.strftime('%Y%m%d-%H%M%S')}.jsonl"
    env = {**os.environ, "PYTHONPATH": "/glint", "VLLM_ENABLE_V1_MULTIPROCESSING": "0"}
    r = subprocess.run([PY, "/glint/stage_c_rescore.py", "all", out], cwd="/glint", env=env)
    runs.commit()
    assert r.returncode == 0, "rescore failed"
    log(f"results in {out}")


@app.local_entrypoint()
def main(what: str = "overfit"):
    log(f"launching Stage C '{what}' on Modal (image build first if anything changed)")
    rescore.remote() if what == "rescore" else checks.remote(what)
    log("done")


if __name__ == "__main__":
    # Training runs from a deployed app: a `modal run` client that goes away (laptop asleep, a killed
    # process) gets its run cancelled even with --detach. Here nothing local has to stay up.
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("math", "mix-general", "mix-routed"), default="math")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-n", type=int, default=200)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--warmstart", action="store_true")
    ap.add_argument("--prompts", choices=("gsm8k", "metamath"), default="gsm8k")
    ap.add_argument("--loss", choices=("exact", "sampled"), default="exact")
    ap.add_argument("--teacher-quant", choices=("none", "fp8", "nvfp4"), default="none")
    ap.add_argument("--wait-log", help="block until the run ends, then write its full log here")
    a = ap.parse_args()
    log(f"deploying {app.name} (image build first if anything changed)")
    with modal.enable_output():
        app.deploy()
    # Two 7B teachers + training + vLLM is ~91 GiB: the mix modes and a quantised teacher (which keeps
    # the bf16 one for eval) need an H200 (141 GB).
    gpu = "H100" if a.mode == "math" and a.teacher_quant == "none" else "H200"
    fc = modal.Function.from_name(app.name, "train").with_options(gpu=gpu).spawn(
        a.steps, a.eval_every, a.eval_n, a.lr, a.warmstart, a.mode, a.prompts, a.loss, a.teacher_quant)
    log(f"spawned {fc.object_id}: mode {a.mode} on an {gpu}. Live log (Ctrl-C to stop watching, the run keeps going):")
    log(f"  modal app logs {app.name} --function-call {fc.object_id} -f")
    if a.wait_log:
        try:
            fc.get()
            log("run finished")
        except Exception as e:
            log(f"run failed: {e!r}")
        with open(a.wait_log, "w") as f:
            subprocess.run(["modal", "app", "logs", app.name, "--function-call", fc.object_id, "--tail", "20000"],
                           stdout=f, stderr=subprocess.STDOUT)
        log(f"full log in {a.wait_log}")
