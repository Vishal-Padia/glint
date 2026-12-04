# glint

A glint is a small beam.

Glint is a small-scale rebuild of **multi-teacher on-policy distillation (MOPD)**, the stage Reflection's [Beam report](https://reflection.ai/documents/beam-model-tech-report) uses to merge specialist models into one student. The report describes the algorithm but ships no code for it. Glint implements it end to end at roughly 1/1000 of the scale, so the whole thing runs on one GPU and anyone can rerun it for a few dollars.

This is a set of experiments and a write-up, not a library. Work in progress.

## What on-policy distillation is

In RL a model gets one reward for a whole answer, and that one number has to be spread over hundreds of tokens. Distillation gives a grade at **every token** instead:

1. The **student** writes its own answers (on-policy).
2. A frozen **teacher** reads those answers and gives its next-token distribution at every position the student wrote.
3. The student is trained to move toward the teacher at those positions, with the reverse KL

   ```
   K = Σ_v p_v · (log p_v − log q_v)        p = student, q = teacher, summed over the vocabulary
   ```

Because the student is graded on its own text, the teacher corrects the mistakes the student actually makes, including the ones it would never see by copying teacher-written text. With more than one teacher, each prompt goes to the teacher that's the expert for it.

## The setup

| role | model |
| ----- | ----- |
| general teacher | Qwen2.5-7B-Instruct |
| code teacher | Qwen2.5-Coder-7B-Instruct |
| student | Qwen2.5-1.5B-Instruct |

All three share one tokenizer, which is what lets the loss compare distributions token by token. The output layers are padded to different widths (152,064 vs 151,936 rows), so the loss only uses the 151,665 real tokens.

Tasks: GSM8K for math, MBPP for code training, and HumanEval for code eval.

## What's here

- **A full-vocabulary reverse-KL kernel in Triton** (`glint/kl_kernel.py`). It computes the exact KL over all 151,665 tokens, forward and backward, without ever materialising the full `[tokens, vocab]` logits. It works like FlashAttention: tile over the vocabulary with an online log-sum-exp, and recompute in the backward pass.
- **A synchronous on-policy loop** (`glint/distill.py`). Each step, vLLM samples from the current student, the teacher(s) score the answers, the student takes one optimizer step on the kernel's loss, and the new weights are copied into vLLM in place. Prompts are routed to a teacher by the dataset they came from.
- **Modal jobs** (`cloud/`) for every experiment: baselines, kernel tests and benchmarks, and training runs.

The questions the project is built to answer:

1. Does the exact full-vocabulary KL beat the cheap sampled-token estimate (`log p_y − log q_y`, what prime-rl's `opd` uses)?
2. How big is the trainer–inference numerical mismatch on a small open stack, and how much does an FP32 LM head remove?
3. Does a quantised (FP8 or 4-bit) teacher put a floor under how good the student can get?

## Results so far

**Kernel** (forward + backward on an H100, against plain PyTorch with full logits):

| tokens | PyTorch | fused | PyTorch memory | fused memory |
| ----- | ----- | ----- | ----- | ----- |
| 1,024 | 11.8 ms | 7.8 ms | 4.1 GB | 1.8 GB |
| 4,096 | 46.6 ms | 30.3 ms | 16.6 GB | 1.8 GB |
| 16,384 | 187.7 ms | 120.5 ms | 66.4 GB | 1.9 GB |

**Baselines** (greedy, our harness):

| | HumanEval | GSM8K |
| ----- | ----- | ----- |
| student 1.5B | 54.9% | 74.8% |
| general 7B | 82.3% | 91.5% |
| coder 7B | 87.8% | 89.2% |

**Distillation on math** (general teacher, full GSM8K test, 1,319 questions):

| | accuracy | KL to teacher |
| ----- | ----- | ----- |
| student, untrained | 74.8% | 0.115 |
| 200 steps | 77.1% | 0.085 |
| 1,000 steps, MetaMathQA prompts | **79.6%** | **0.078** |

The student improves, but slowly. Most of the KL drop happens in the first 50 steps, and 1,000 steps close about 29% of the gap to the teacher.

**Two teachers with routing** (16 math + 16 code prompts per step, 200 steps):

| | GSM8K | HumanEval | KL to coder |
| ----- | ----- | ----- | ----- |
| general teacher for everything | 76.5% | 56.7% | 0.097 |
| code routed to the coder | 76.5% | 56.1% | 0.081 |

Routing pulls the student closer to the code expert but doesn't measurably change code accuracy. The teachers are only 5.5 points apart on HumanEval, and 164 problems can't detect the ~1-point effect that leaves room for.

Other findings: an SFT warm-start on teacher answers didn't help (the student already writes like its 7B sibling), and MBPP's prompt format leaked habits into HumanEval answers until the prompts were rebuilt in HumanEval's style.

## Stages

- [x] **Stage A:** prime-rl's stock `opd`, end to end, to see the plumbing and measure trainer–inference mismatch
- [x] **Stage B:** the full-vocabulary reverse-KL kernel, tested against a float64 reference, then benchmarked and tuned
- [x] **E0:** baselines and student→teacher KL before any training
- [x] **Stage C:** the on-policy loop, warm-start, second teacher with routing, a 1,000-step run
- [ ] Exact vs sampled-token KL
- [ ] Quantised teachers
- [ ] FP32 LM head and mismatch

## Layout

```
glint/
  kl_reference.py     float64 reverse KL, the ground truth for the kernel
  kl_kernel.py        Triton kernel: forward, backward, chunked wrappers, autograd
  distill.py          kl_loss, sft_loss, train_step, sampling, weight sync, the loop
cloud/
  images.py           Modal image with the prime-rl environment
  qwen2_parity.py     prime-rl Qwen2 model vs Hugging Face (random weights)
  qwen2_real_weights.py  the same on real Qwen2.5-0.5B weights
  stage_a_opd.py      Stage A: prime-rl opd run (configs/stage_a_opd.toml)
  kl_kernel_test.py   kernel correctness tests
  kl_bench.py         kernel vs PyTorch benchmark
  kl_tune.py          launch-settings sweep
  e0_baselines.py     E0 baselines (e0_worker.py holds the tasks and graders)
  stage_c.py          Stage C: checks and training-run launcher
  stage_c_checks.py   kl_loss, overfit and weight-sync checks
  stage_c_train.py    the training run: data, models, eval
  stage_c_warmstart.py  SFT warm-start on teacher answers
third_party/prime-rl  prime-rl fork with Qwen2 / Qwen2.5 support
```

## Running it

```bash
git clone --recurse-submodules https://github.com/Vishal-Padia/glint.git
cd glint
uv sync
```

```bash
uv run python -m glint.kl_reference
```

That runs the float64 reference's self-checks locally. Everything else needs a GPU and runs on [Modal](https://modal.com) (`uv run modal setup` once). Triton has no macOS wheels, so the kernel is only tested there.

```bash
uv run modal run cloud/kl_kernel_test.py
```

```bash
uv run modal run cloud/e0_baselines.py
```

```bash
uv run modal run cloud/stage_c.py --what overfit
```

Training runs are launched from a deployed app, so they keep going if your laptop sleeps:

```bash
uv run python cloud/stage_c.py --mode math --steps 200
```

```bash
uv run python cloud/stage_c.py --mode math --prompts metamath --steps 1000 --eval-every 50
```

```bash
uv run python cloud/stage_c.py --mode mix-routed --steps 200
```

- `--mode math` uses one H100. `mix-general` and `mix-routed` hold two 7B teachers and need an H200.
- `--warmstart` adds the SFT warm-start before the loop.
- `--wait-log logs/<name>.log` waits for the run and saves its full log.
- A 200-step run takes about 30 minutes, roughly $2 on an H100 or $2.60 on an H200.
- Results land on the `glint-runs` Modal volume: metrics, every eval's answers, and the trained student.

Stage A logs to Weights & Biases and reads `WANDB_API_KEY` from a `.env` file in the repo root.

## References

- Reflection, [Beam Model Technical Report](https://reflection.ai/documents/beam-model-tech-report), Section 4.3
- Thinking Machines, [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Agarwal et al., [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649)
- [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl), whose `opd` is the sampled-token baseline
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135), for the tiling and recompute pattern
