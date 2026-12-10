# glint

A glint is a small beam.

Glint is a small-scale rebuild of **multi-teacher on-policy distillation (MOPD)**, the stage Reflection's [Beam report](https://reflection.ai/documents/beam-model-tech-report) uses to merge specialist models into one student. The report describes the algorithm but ships no code for it. Glint implements it end to end at roughly 1/1000 of the scale, so the whole thing runs on one GPU and anyone can rerun it for a few dollars.

This is a set of experiments and a write-up, not a library.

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

- **A full-vocabulary reverse-KL kernel in Triton** (`glint/kl_kernel.py`). It computes the exact KL over all 151,665 tokens, forward and backward, without ever materialising the full `[tokens, vocab]` logits. The kernel design follows Reflection's [Beam tech report](https://reflection.ai/documents/beam-model-tech-report), in the section "Memory-Efficient Full-Vocabulary Reverse KL Computation via Blocking" (Algorithm 1): chunk the token positions, tile over the vocabulary, keep online softmax statistics, release the logit buffers, and recompute the logits in the backward pass. Glint's kernel is a from-scratch Triton implementation of that design at small scale, not a new kernel design.
- **A synchronous on-policy loop** (`glint/distill.py`). Each step, vLLM samples from the current student, the teacher(s) score the answers, the student takes one optimizer step on the kernel's loss, and the new weights are copied into vLLM in place. Prompts are routed to a teacher by the dataset they came from.
- **Modal jobs** (`cloud/`) for every experiment: baselines, kernel tests and benchmarks, training runs, and the measurements behind the three questions below.

The questions the project is built to answer, and the short answers at this scale:

1. **Does the exact full-vocabulary KL beat the cheap sampled-token estimate** (`log p_y − log q_y`, what prime-rl's `opd` uses)? Slightly, on closeness to the teacher, and it's faster on one GPU. Accuracy ties.
2. **How big is the trainer–inference mismatch on a small open stack, and how much does an FP32 LM head remove?** 2.7e-4 nats/token by default; fp32 logits on both sides bring it to 8.7e-5, Beam's floor.
3. **Does a quantised teacher put a floor under how good the student can get?** Not measurably: a weight-only NVFP4 teacher trains students as close to the real teacher as the bf16 one does.

## Results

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

The student's exact KL to each teacher before training, on its own answers (nats/token). On math it's closer to the coder, even though the general teacher is better at math: KL measures similarity, not quality.

| student's answers | KL to coder | KL to general |
| ----- | ----- | ----- |
| HumanEval | 0.145 | 0.256 |
| GSM8K | 0.099 | 0.115 |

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

**Exact vs sampled-token KL** (math, 200 steps, two runs each; the eval KL is always the exact one):

| loss | GSM8K | KL to teacher | train time per step |
| ----- | ----- | ----- | ----- |
| exact (kernel) | 77.3% / 76.5% | 0.0845 / 0.0857 | 5.3 s |
| sampled token | 77.0% / 77.0% | 0.0892 / 0.0884 | 7.6 s |

The sampled loss is an unbiased one-sample estimate of the exact gradient (cosine 0.92 on a real batch). It still needs every logit for the log-sum-exp, so on one GPU it saves nothing and needs a smaller micro-batch. Its saving in a distributed setup is transport: one number per token instead of a whole distribution.

**Quantised teacher** (simulated weight-only quantisation of the 7B teacher's transformer blocks):

| teacher | KL from the bf16 teacher | same top-1 token |
| ----- | ----- | ----- |
| FP8 (E4M3, per-row scale) | 0.0012 | 99.4% |
| NVFP4 (E2M1, blocks of 16) | 0.0106 | 97.9% |

| student trained against | GSM8K | KL to the **bf16** teacher |
| ----- | ----- | ----- |
| nothing (untrained) | 74.7% | 0.1148 |
| bf16 teacher | 77.3% / 76.5% | 0.0845 / 0.0857 |
| NVFP4 teacher | 78.9% / 77.4% | 0.0854 / 0.0866 |

All students rescored on one H100 with the same full-test eval. The 4-bit teacher leaves no measurable floor: the student plateaus around 0.085 for its own reasons, and most of what quantisation blurs is detail a 1.5B couldn't copy anyway. Real W4A4 quantisation or a stronger student could still find one.

**FP32 LM head and trainer–inference mismatch** (same weights, k3 KL estimate per token, 256 vLLM answers at temperature 1):

| | trainer, bf16 logits | trainer, fp32 logits |
| ----- | ----- | ----- |
| vLLM, bf16 head (default) | 2.66e-4 | 1.83e-4 |
| vLLM, fp32 head (`hf_overrides={"head_dtype": "float32"}`) | 1.80e-4 | **8.69e-5** |

The transformer body contributes ~0.9e-4 and each bf16 head another ~0.9e-4, so the head is two thirds of the default mismatch.

**Left for later:** code routing with far more code prompts and a bigger code eval; a sampled-loss run at top_p 1.0; real W4A4 quantisation or a stronger student; exact vs sampled at equal wall-clock with a separate teacher server.

## Stages

- [x] **Stage A:** prime-rl's stock `opd`, end to end, to see the plumbing and measure trainer–inference mismatch
- [x] **Stage B:** the full-vocabulary reverse-KL kernel, tested against a float64 reference, then benchmarked and tuned
- [x] **E0:** baselines and student→teacher KL before any training
- [x] **Stage C:** the on-policy loop, warm-start, second teacher with routing, a 1,000-step run
- [x] Exact vs sampled-token KL
- [x] Quantised teachers
- [x] FP32 LM head and mismatch

## Layout

```
glint/
  kl_reference.py     float64 reverse KL, the ground truth for the kernel
  kl_kernel.py        Triton kernel: forward, backward, chunked wrappers, autograd
  distill.py          kl_loss, sampled_kl_loss, sft_loss, train_step, sampling, weight sync, the loop
cloud/
  images.py           Modal image with the prime-rl environment
  qwen2_parity.py     prime-rl Qwen2 model vs Hugging Face (random weights)
  qwen2_real_weights.py  the same on real Qwen2.5-0.5B weights
  stage_a_opd.py      Stage A: prime-rl opd run (configs/stage_a_opd.toml)
  kl_kernel_test.py   kernel correctness tests
  kl_bench.py         kernel vs PyTorch benchmark
  kl_tune.py          launch-settings sweep
  e0_baselines.py     E0 baselines (e0_worker.py holds the tasks and graders)
  stage_c.py          Stage C: checks, rescore and training-run launcher
  stage_c_checks.py   kl_loss, overfit, weight-sync and sampled-vs-exact checks
  stage_c_train.py    the training run: data, models, eval
  stage_c_warmstart.py  SFT warm-start on teacher answers
  stage_c_rescore.py  rescores saved students on one GPU type
  quant_gap.py        how far FP8 / NVFP4 move the teacher (quant_gap_worker.py: the quantisers)
  mismatch.py         trainer–vLLM mismatch with bf16 vs fp32 LM heads (mismatch_worker.py)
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

```bash
uv run python cloud/stage_c.py --mode math --loss sampled
```

```bash
uv run python cloud/stage_c.py --mode math --teacher-quant nvfp4
```

- `--mode math` uses one H100. `mix-general`, `mix-routed` and `--teacher-quant` hold two 7B teachers and need an H200.
- `--warmstart` adds the SFT warm-start before the loop.
- `--loss sampled` trains on the sampled-token estimate instead of the kernel's exact KL.
- `--wait-log logs/<name>.log` waits for the run and saves its full log.
- A 200-step run takes about 30 minutes, roughly $2 on an H100 or $2.60 on an H200.
- Results land on the `glint-runs` Modal volume: metrics, every eval's answers, and the trained student.

The one-off measurements:

```bash
uv run modal run cloud/stage_c.py --what sampled
```

```bash
uv run modal run cloud/quant_gap.py
```

```bash
uv run modal run cloud/mismatch.py
```

```bash
uv run modal run cloud/stage_c.py --what rescore
```

`rescore` expects the students listed in `cloud/stage_c_rescore.py`; edit `RUNS` to point at your own runs.

Stage A logs to Weights & Biases and reads `WANDB_API_KEY` from a `.env` file in the repo root.

## References

- Reflection, [Beam Model Technical Report](https://reflection.ai/documents/beam-model-tech-report), Section 4.3, and the section "Memory-Efficient Full-Vocabulary Reverse KL Computation via Blocking" with Algorithm 1 (blockwise reverse KL), which `glint/kl_kernel.py` implements
- Thinking Machines, [On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- Agarwal et al., [Generalized Knowledge Distillation](https://arxiv.org/abs/2306.13649)
- [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl), whose `opd` is the sampled-token baseline
- Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135), the IO-aware tiling and recompute principles the Beam report's blocked KL builds on
