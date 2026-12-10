# Glint: on-policy distillation, small enough to rerun

*A glint is a small beam.*

Reflection's [Beam report](https://reflection.ai/documents/beam-model-tech-report) has a section on how they merged specialist models into one student with **multi-teacher on-policy distillation**. It describes the algorithm but ships no code. So I rebuilt it at roughly 1/1000 scale: one GPU, a few dollars per run, everything in [one repo](https://github.com/Vishal-Padia/glint).

- **Student:** [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- **Teachers:** [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) for general stuff, [Qwen2.5-Coder-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-7B-Instruct) for code

I came in knowing inference and a bit of kernel work, and close to nothing about RL. This turned out to be a good way in. You get every moving part of an RL system (a policy that samples, weights pushed to an inference engine, numerical mismatch) without having to design a reward.

## The idea

In RL you get one reward for a whole answer, and it gets smeared across hundreds of tokens. One bad line and every token in the answer gets pushed down, including all the ones that were fine.

Distillation grades every token instead. The student writes an answer, the teacher reads it, and at each position you compare the two next-token distributions with the reverse KL:

```
K = Σ_v p_v · (log p_v − log q_v)      p = student, q = teacher
```

"On-policy" just means the student is graded on text it wrote itself, so the teacher corrects the mistakes the student actually makes. [Thinking Machines' post](https://thinkingmachines.ai/blog/on-policy-distillation/) is a great longer intro.

You can compute K two ways. The cheap way only looks at the token the student sampled (`log p_y − log q_y`), which is what [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)'s `opd` does. The exact way sums over the whole vocabulary, about 150k tokens. Comparing those two was one of the three questions I wanted to answer:

1. Is the exact KL actually better than the sampled one?
2. Does a quantised (4-bit) teacher hold the student back?
3. How much does an FP32 LM head reduce the mismatch between trainer and inference engine?

One thing to check before anything else: a full-vocabulary KL only makes sense if token 42 means the same thing in both models. All three Qwen tokenizers are byte-identical, phew. The output layers are padded to different widths, though, so the loss has to cut them down to the 151,665 real tokens *before* the softmax.

## A kernel that never builds the logits

One row of logits is ~600 KB in fp32. A training batch of 16k tokens would need ~10 GB of logits per model. The kernel design here follows Reflection's [Beam tech report](https://reflection.ai/documents/beam-model-tech-report), in the section "Memory-Efficient Full-Vocabulary Reverse KL Computation via Blocking" (Algorithm 1): chunk the token positions, tile over the vocabulary, keep online softmax statistics, release the logit buffers, and recompute the logits in the backward pass. So I implemented the Beam report's blocked design in Triton: [my kernel](https://github.com/Vishal-Padia/glint/blob/main/glint/kl_kernel.py) is my own implementation of that design at small scale, not a new kernel design. As the report notes, it follows the same IO-aware principles as [FlashAttention](https://arxiv.org/abs/2205.14135): walk the vocabulary in tiles, keep a running max and sum, and never hold a full row.

Following the report's blockwise accumulation, each token's KL is built up one vocabulary tile at a time, using

```
K = Σ p_v (s_v − t_v) + (lse_t − lse_s)
```

where `s` and `t` are the raw student and teacher logits. As in the report, the forward pass saves each token's KL and softmax normalizers, and the backward pass recomputes the logits chunk by chunk. With those saved, the gradient `∂K/∂s_j = p_j (log p_j − log q_j − K)` needs no reductions.

![Peak memory, PyTorch vs the fused kernel](https://raw.githubusercontent.com/Vishal-Padia/glint/main/figures/kernel_memory.png)

It ended up 1.56x faster than plain PyTorch at 16k tokens, but the real win is memory. It stays flat no matter how many tokens you throw at it.

Getting there involved the usual kernel pain: NaNs from `0 · NaN` on padded columns, an int32 overflow that Triton happily turned into reading garbage, and a gradient arriving with stride 0 that the kernel read as contiguous. My favourite: the biggest speedup came from a line *outside* the kernel, where I was copying a 933 MB matrix every chunk. Profile before you guess.

## How far apart are they?

Before training, I measured all three models with greedy decoding on [GSM8K](https://huggingface.co/datasets/openai/gsm8k) (math) and [HumanEval](https://github.com/openai/human-eval) (code):

| | HumanEval | GSM8K |
| ----- | ----- | ----- |
| student 1.5B | 54.9% | 74.8% |
| general 7B | 82.3% | 91.5% |
| coder 7B | 87.8% | 89.2% |

Then something I didn't expect. On math answers, the student's KL is *lower* to the coder (0.099) than to the general teacher (0.115), even though the general teacher is better at math. KL tells you how similar two models' habits are, not which one is right. Most of a math answer is phrasing, and only a few tokens decide the answer.

That one stuck with me for the whole project: **KL is the training signal, not the scorecard.** Accuracy on held-out questions is the scorecard.

## The loop

![The on-policy loop](https://raw.githubusercontent.com/Vishal-Padia/glint/main/figures/loop.png)

[The loop](https://github.com/Vishal-Padia/glint/blob/main/glint/distill.py) runs on a single GPU (an H100, or an H200 when two 7B teachers have to fit). Each step, the student writes 4 answers to 32 prompts with [vLLM](https://github.com/vllm-project/vllm), the teacher scores them, the student takes one optimizer step, and the new weights get copied into vLLM. vLLM runs in the same process, so the sync takes about 0.2 s. Because it syncs every step, the samples are never stale and I don't need importance ratios.

A few things that bit me:

- **bf16 can't hold tiny updates.** An update of 3e-6 to a weight near 0.02 rounds away to nothing in bf16. The student needs fp32 master weights.
- **Reset vLLM's prefix cache after every sync.** Otherwise it reuses attention keys the old weights computed.
- **Gradient checkpointing in Hugging Face only works in `train()` mode.** My first try changed nothing because of it.

## Does it work? Yes, slowly

The first 200-step runs (~$2 each) gave about +2 points on GSM8K, which is right at the edge of noise. So I ran it for 1,000 steps. That needs 32,000 prompts, and GSM8K's train set only has 7,473. But distillation doesn't need reference answers, only prompts, because the teacher grades every token. So I used [MetaMathQA](https://huggingface.co/datasets/meta-math/MetaMathQA)'s rewrites of GSM8K *train* questions (I checked that none of them come from the test set).

![KL to the teacher over 1,000 steps](https://raw.githubusercontent.com/Vishal-Padia/glint/main/figures/long_run.png)

The student went from **74.8% to 79.6%** on the full GSM8K test set, about four standard errors. Most of the KL drop happens in the first 50 steps. After that it's a slow grind, and halfway through I wrongly read the flat stretch as a wall. It closed about 29% of the gap to the teacher, for two hours and ~$8.60 on one H100.

Two side quests didn't pan out:

- **Fine-tuning on teacher answers first (SFT warm-start):** no gain. The student already writes like its 7B sibling, so there was nothing to fix.
- **Routing code prompts to the coder teacher:** the student did get closer to the coder, but HumanEval didn't move. HumanEval has only 164 problems, so one standard error is ~4 points, and the effect I could hope for was about 1 point. In hindsight the experiment couldn't have shown anything. Along the way, [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)'s prompt format taught the student to append `assert` statements to its answers, which I only caught by reading the outputs. Read your outputs.

## Question 1: exact vs sampled KL

The sampled loss only looks at the token the student actually wrote and runs a policy gradient on it. On average its gradient equals the exact one, so it's the same thing with more noise. On a real batch the two gradients had a cosine of 0.92.

I expected it to be the cheap option, but it isn't. To get `log q(y)` you still need a logsumexp over the whole vocabulary, so you need every logit anyway. In prime-rl the saving is in *transport*: the teacher server sends one number per token instead of a whole distribution. On one GPU there's nothing to transport.

Two runs of each, 200 steps:

- **Accuracy:** a tie (76.9% vs 77.0% averaged).
- **KL to the teacher:** exact ends a bit closer (0.085 vs 0.089), consistent across runs.
- **Speed:** exact is ~1.4x faster per step on one GPU (5.3 s vs 7.6 s).

So on one GPU, just compute the exact KL.

## Question 2: does a 4-bit teacher hurt?

Scoring every token with a 7B teacher is the most expensive part of the loop, so it's tempting to quantise the teacher. I simulated FP8 and NVFP4 by rounding the teacher's weights to each format and back. FP8 barely moves the teacher. NVFP4 moves it ten times more, though it still picks the same top token 98% of the time.

Then I trained students against the NVFP4 teacher and scored them against the *real* bf16 teacher. That's the honest scorecard, because the 4-bit teacher grading its own students would flatter itself.

![KL to the real teacher for each training setup](https://raw.githubusercontent.com/Vishal-Padia/glint/main/figures/three_arms.png)

No measurable floor. Students trained by the 4-bit teacher land right next to the ones trained by the real teacher. My best guess at why: the student plateaus around 0.085 for its own reasons (a 1.5B can't copy everything a 7B does), and the blur from quantisation mostly lands on details the student couldn't copy anyway.

The funny part: rounding the teacher's weights to 4 bits cost the student *less* than switching to the sampled loss did.

This answer belongs to this scale, though. A stronger student, a longer run, or real 4-bit activations (I only quantised weights) could still hit a floor.

## Question 3: the FP32 LM head

Even with identical weights, vLLM and the trainer disagree a little on log-probs: different kernels, KV cache vs full forward, bf16 rounding. Beam reports a floor of 8.7e-5 nats per token with an FP32 LM head.

The head is a natural suspect because logits are big numbers. A logit near 20 in bf16 can only move in steps of 0.125. vLLM has a built-in switch for this (`hf_overrides={"head_dtype": "float32"}`), so I sampled with both settings and scored the same tokens in the trainer with bf16 and fp32 logits.

![Trainer–inference mismatch for each head setting](https://raw.githubusercontent.com/Vishal-Padia/glint/main/figures/mismatch.png)

With fp32 on both sides I got 8.7e-5, Beam's number exactly. The default is three times worse. The four bars fit a simple model: ~0.9e-4 from the transformer body, plus ~0.9e-4 for each side that uses a bf16 head. So the head is two thirds of the mismatch, and one flag removes it.

My loop syncs every step and doesn't need importance ratios, so this barely matters here. In asynchronous RL, where the importance ratio is built from exactly these log-probs, it matters a lot. The whole measurement took three minutes and about $1.

## What I'm taking away

- KL and accuracy measure different things. Twice KL moved for reasons that had nothing to do with quality.
- Know your noise floor before designing the experiment. My first "gain" on GSM8K was mostly run-to-run wiggle.
- Read what the model actually writes. Metrics alone would never have caught the `assert` habit.
- Distillation only needs prompts, which makes cheap rewritten datasets usable.

All of it ran on [Modal](https://modal.com) for roughly $60.

## Left for later

Each of these needs more than another 200-step run:

- Code routing with far more code prompts and a code eval big enough to see a 1–2 point effect.
- A sampled-loss run at top_p 1.0, to check whether its small KL gap comes from never sampling rare tokens.
- Real W4A4 quantisation, or a stronger student, to look for the floor I didn't find.
- Exact vs sampled at equal wall-clock with a separate teacher server, where the sampled loss actually saves something.

The code, logs and how to rerun everything are in the [repo](https://github.com/Vishal-Padia/glint).
