"""Gantt-style kernel timeline: plain vs turboquant MegaMoE forward.

Data: median steady-state iteration per config, device 0, from the nsys
sqlite exports (see fwd_20260712_megamoe.md nsys section). t=0 is the first
op of the forward. Full timeline on top; the sub-15 us staging ops get a
zoom panel (separate axis, same scale family) since they are sub-pixel on a
1.2 ms axis.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e1"

# entity -> color (reference categorical palette, fixed order; same entity =
# same hue in both panels)
COLORS = {
    "mega fused kernel": "#2a78d6",       # blue
    "topk-reduce tail": "#1baf7a",        # aqua
    "activation quant": "#eda100",        # yellow
    "staging copies": "#008300",          # green
    "rotation GEMM (tq)": "#4a3aa7",      # violet
    "output zero": "#e34948",             # red
}
ROW_ORDER = [
    "staging copies", "rotation GEMM (tq)", "output zero",
    "activation quant", "mega fused kernel", "topk-reduce tail",
]

# (entity, start_us, dur_us) — median iteration, device 0
PLAIN = [
    ("staging copies", 0.00, 8.10),      # x bf16 copy (29 MB)
    ("staging copies", 30.27, 1.70),     # topk idx
    ("staging copies", 43.33, 1.63),     # topk weights
    ("output zero", 56.83, 8.70),
    ("activation quant", 95.90, 7.62),
    ("mega fused kernel", 152.26, 980.70),
    ("topk-reduce tail", 1133.79, 39.42),
]
TQ = [
    ("rotation GEMM (tq)", 0.00, 10.82),  # replaces the x copy
    ("staging copies", 31.30, 1.73),
    ("staging copies", 45.25, 1.70),
    ("output zero", 60.13, 8.70),
    ("activation quant", 101.34, 7.42),
    ("mega fused kernel", 168.42, 1014.34),
    ("topk-reduce tail", 1183.71, 39.20),
]
PANELS = [
    ("plain mxfp8 (group_hint=160) — 1173 us, gaps ~125 us", PLAIN),
    ("turboquant mxfp8 (group_hint=128) — 1223 us, gaps ~139 us", TQ),
]
ZOOM_END = 130.0


def draw(ax, ops, xmax, zoom=False):
    ax.set_facecolor(SURFACE)
    n = len(ROW_ORDER)
    for i, _ in enumerate(ROW_ORDER):
        if i % 2:
            ax.axhspan(n - 1 - i - 0.5, n - 1 - i + 0.5, color=GRID, alpha=0.25, lw=0)
    for name, t0, dur in ops:
        if zoom and t0 > ZOOM_END:
            continue
        y = n - 1 - ROW_ORDER.index(name)
        ax.add_patch(Rectangle((t0, y - 0.32), dur, 0.64,
                               facecolor=COLORS[name], edgecolor=SURFACE, lw=0.5))
        label = f"{dur:.1f}" if dur < 100 else f"{dur:.0f} us"
        if zoom or dur > 20:
            ax.text(t0 + dur + xmax * 0.006, y, label, va="center", ha="left",
                    fontsize=7.5, color=INK2)
    ax.set_xlim(-xmax * 0.01, xmax)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(reversed(ROW_ORDER)), fontsize=8, color=INK)
    ax.tick_params(axis="x", labelsize=8, colors=INK2, length=3)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


fig, axes = plt.subplots(2, 2, figsize=(13, 5.6), width_ratios=[2.1, 1.0])
fig.patch.set_facecolor(SURFACE)
for row, (title, ops) in enumerate(PANELS):
    end = ops[-1][1] + ops[-1][2]
    draw(axes[row][0], ops, xmax=end * 1.05)
    axes[row][0].set_title(title, fontsize=9.5, color=INK, loc="left", pad=6)
    draw(axes[row][1], ops, xmax=ZOOM_END, zoom=True)
    axes[row][1].set_title("zoom: staging phase (first 130 us)",
                           fontsize=8.5, color=INK2, loc="left", pad=6)
    axes[row][1].set_yticklabels([])
axes[1][0].set_xlabel("time within one forward (us)", fontsize=8.5, color=INK2)
axes[1][1].set_xlabel("time (us)", fontsize=8.5, color=INK2)

handles = [Patch(facecolor=COLORS[k], label=k) for k in ROW_ORDER]
fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
           fontsize=8, bbox_to_anchor=(0.5, -0.015))
fig.suptitle(
    "MegaMoE forward kernel timeline — one median iteration, rank 0 of 4 "
    "(2048 tokens/rank, 256 experts, top-8, H=7168)",
    fontsize=10.5, color=INK, x=0.02, ha="left",
)
fig.tight_layout(rect=(0, 0.04, 1, 0.94))
out = __file__.replace("plot_gantt.py", "kernel_gantt_20260712.png")
fig.savefig(out, dpi=170, facecolor=SURFACE, bbox_inches="tight")
print("wrote", out)
