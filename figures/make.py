import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).parent
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def save(fig, name):
    fig.savefig(HERE / name)
    plt.close(fig)
    print("wrote", name)


def loop():
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.set_axis_off()
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    boxes = {
        "sample": (0.3, 2.3, "1. Student writes\nanswers (vLLM)"),
        "score": (3.7, 2.3, "2. Teacher reads them,\ngives its distribution\nat every token"),
        "update": (7.1, 2.3, "3. Reverse KL,\none optimizer step"),
        "sync": (3.7, 0.2, "4. Copy new weights\ninto vLLM"),
    }
    for x, y, text in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y), 2.6, 1.4, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc="#eef5fd", ec=BLUE, lw=1.5))
        ax.text(x + 1.3, y + 0.7, text, ha="center", va="center", fontsize=10.5)
    arrow = dict(arrowstyle="-|>", mutation_scale=16, color=INK2, lw=1.5)
    ax.add_patch(FancyArrowPatch((2.95, 3.0), (3.65, 3.0), **arrow))
    ax.add_patch(FancyArrowPatch((6.35, 3.0), (7.05, 3.0), **arrow))
    ax.add_patch(FancyArrowPatch((8.4, 2.25), (6.35, 0.9), connectionstyle="arc3,rad=-0.25", **arrow))
    ax.add_patch(FancyArrowPatch((3.65, 0.9), (1.6, 2.25), connectionstyle="arc3,rad=-0.25", **arrow))
    save(fig, "loop.png")


def kernel_memory():
    tokens = ["1k", "4k", "16k"]
    torch_gb, fused_gb = [4.1, 16.6, 66.4], [1.8, 1.8, 1.9]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = range(len(tokens))
    w = 0.36
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], torch_gb, w, color=ORANGE, label="PyTorch, full logits")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], fused_gb, w, color=BLUE, label="fused Triton kernel")
    ax.bar_label(b1, fmt="%.1f GB", padding=3, color=INK2, fontsize=9.5)
    ax.bar_label(b2, fmt="%.1f GB", padding=3, color=INK2, fontsize=9.5)
    ax.set_xticks(list(x), tokens)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("tokens per batch")
    ax.set_ylabel("peak GPU memory (GB)")
    ax.set_title("Memory stays flat with the fused kernel")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "kernel_memory.png")


def long_run():
    lines = (HERE.parent / "logs" / "stage_c_metamath_1000.log").read_text().splitlines()
    pts = [re.search(r"eval @ step (\d+): gsm8k acc ([\d.]+)%, held-out KL ([\d.]+)", l) for l in lines]
    pts = [(int(m[1]), float(m[3])) for m in pts if m][:-1]  # last line is the full-test eval
    steps, kl = zip(*pts)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(steps, kl, color=BLUE, lw=2, marker="o", ms=4)
    ax.annotate("most of the drop:\nfirst 50 steps", (50, kl[1]), (170, 0.105), color=INK2, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.annotate("then a slow drift down", (800, kl[16]), (650, 0.097), color=INK2, fontsize=10,
                arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    ax.set_xlabel("training step")
    ax.set_ylabel("KL to teacher (nats/token)")
    ax.set_title("1,000 steps: the student keeps getting closer, slowly")
    ax.text(1000, 0.116, "GSM8K: 74.8% → 79.6%", ha="right", va="top", fontsize=11, color=INK)
    save(fig, "long_run.png")


def three_arms():
    arms = [("bf16 teacher,\nexact loss", [0.0845, 0.0857], BLUE),
            ("NVFP4 teacher,\nexact loss", [0.0854, 0.0866], AQUA),
            ("bf16 teacher,\nsampled loss", [0.0892, 0.0884], ORANGE)]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, (name, kls, c) in enumerate(arms):
        ax.plot([min(kls), max(kls)], [i, i], color=c, lw=2, alpha=0.5)
        ax.scatter(kls, [i, i], s=70, color=c, edgecolor="white", linewidth=2, zorder=3)
    ax.set_yticks(range(3), [a[0] for a in arms])
    ax.invert_yaxis()
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(0.0835, 0.0905)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("student's KL to the real bf16 teacher after 200 steps (lower is closer)")
    ax.set_title("A 4-bit teacher costs less than the sampled loss")
    save(fig, "three_arms.png")


def mismatch():
    labels = ["bf16 / bf16\n(default)", "bf16 / fp32", "fp32 / bf16", "fp32 / fp32"]
    vals = [2.66, 1.83, 1.80, 0.869]
    colors = [ORANGE, "#9aa5b1", "#9aa5b1", BLUE]
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    bars = ax.bar(labels, vals, 0.6, color=colors)
    ax.bar_label(bars, labels=[f"{v:.2f}e-4" for v in vals], padding=3, color=INK2, fontsize=9.5)
    ax.axhline(0.87, color=INK2, lw=1, ls="--")
    ax.text(-0.3, 0.93, "Beam's floor, 8.7e-5", ha="left", va="bottom", fontsize=9.5, color=INK2)
    ax.set_ylim(0, 3.0)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("vLLM head / trainer logits")
    ax.set_ylabel("mismatch KL (×1e-4 nats/token)")
    ax.set_title("FP32 logits on both sides cut the mismatch 3x")
    save(fig, "mismatch.png")


if __name__ == "__main__":
    loop()
    kernel_memory()
    long_run()
    three_arms()
    mismatch()
