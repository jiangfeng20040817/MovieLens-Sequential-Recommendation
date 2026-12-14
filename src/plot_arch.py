"""Draw the model architecture / pipeline schematic used in the paper (Figure 2).

Everything is hand-drawn with matplotlib patches so the figure stays vector-sharp
and matches the colour palette of the other figures.

Usage: python src/plot_arch.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

try:
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:
    ROOT = os.getcwd()
FIG_DIR = os.path.join(ROOT, "figures")

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

INK = "#1F2A37"
BLUE, ORANGE, GREEN, RED, PURPLE = "#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"
LIGHT = {BLUE: "#E8EFF8", ORANGE: "#FCF0E6", GREEN: "#E9F5EC", RED: "#FAECEC",
         PURPLE: "#EFEBF7"}


def box(ax, x, y, w, h, text, color=BLUE, fs=8.4):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.008,rounding_size=0.02",
                                fc=LIGHT[color], ec=color, lw=1.1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK)


def arrow(ax, p1, p2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=9,
                                 color="#6B7280", lw=1.0, linestyle=ls,
                                 shrinkA=1, shrinkB=1))


def panel(ax, title):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title(title, fontsize=9.2, color=INK, pad=3)


def draw_mlp(ax):
    panel(ax, "(a) MLP / NCF 基准")
    y1, y2 = 0.72, 0.30
    box(ax, 0.10, y1, 0.18, 0.15, "用户 ID")
    box(ax, 0.10, y2, 0.18, 0.15, "电影 ID")
    box(ax, 0.36, y1, 0.18, 0.15, "用户嵌入")
    box(ax, 0.36, y2, 0.18, 0.15, "电影嵌入")
    box(ax, 0.58, 0.51, 0.14, 0.15, "拼接")
    box(ax, 0.84, 0.51, 0.28, 0.26, "MLP 128→64\nσ 打分", ORANGE)
    for y in (y1, y2):
        arrow(ax, (0.19, y), (0.27, y))
        arrow(ax, (0.45, y), (0.51, 0.51))
    arrow(ax, (0.65, 0.51), (0.70, 0.51))
    ax.text(0.5, 0.08, "不使用历史序列，仅建模用户-电影静态交互", ha="center",
            fontsize=7.2, color="#6B7280")


def draw_cnn(ax):
    panel(ax, "(b) 1D-CNN")
    box(ax, 0.12, 0.50, 0.22, 0.42, "历史序列\nL×d 嵌入", GREEN)
    box(ax, 0.38, 0.50, 0.22, 0.42, "转置为\nd×L 特征图", GREEN)
    box(ax, 0.64, 0.50, 0.22, 0.42, "Conv1d k=1/2/3\n最大池化", ORANGE)
    box(ax, 0.89, 0.50, 0.21, 0.28, "FC → 64\n与候选内积", ORANGE)
    arrow(ax, (0.23, 0.50), (0.27, 0.50))
    arrow(ax, (0.49, 0.50), (0.53, 0.50))
    arrow(ax, (0.75, 0.50), (0.78, 0.50))
    ax.text(0.5, 0.10, "多尺度卷积捕捉相邻若干次评分的局部兴趣片段", ha="center",
            fontsize=7.2, color="#6B7280")


def draw_gru(ax):
    panel(ax, "(c) GRU / LSTM")
    box(ax, 0.12, 0.50, 0.22, 0.42, "历史序列\nx1 … xT", GREEN)
    box(ax, 0.38, 0.50, 0.22, 0.42, "GRU\n逐时刻更新 h_t", ORANGE)
    box(ax, 0.64, 0.50, 0.22, 0.30, "h_T 投影", ORANGE)
    box(ax, 0.89, 0.50, 0.21, 0.26, "与候选\n内积打分", RED, fs=7.8)
    arrow(ax, (0.23, 0.50), (0.27, 0.50))
    arrow(ax, (0.49, 0.50), (0.53, 0.50))
    arrow(ax, (0.75, 0.50), (0.78, 0.50))
    ax.text(0.5, 0.10, "循环隐状态累积长期兴趣，末步表示当前偏好", ha="center",
            fontsize=7.2, color="#6B7280")


def draw_sasrec(ax):
    panel(ax, "(d) SASRec（轻量 Transformer）")
    box(ax, 0.12, 0.50, 0.22, 0.42, "序列 +\n位置嵌入", GREEN)
    box(ax, 0.38, 0.50, 0.22, 0.42, "因果自注意力\nFFN × 2", PURPLE)
    box(ax, 0.64, 0.50, 0.22, 0.32, "LayerNorm\n取末位 h_T", PURPLE)
    box(ax, 0.89, 0.50, 0.21, 0.26, "与候选\n电影内积", RED, fs=7.8)
    arrow(ax, (0.23, 0.50), (0.27, 0.50))
    arrow(ax, (0.49, 0.50), (0.53, 0.50))
    arrow(ax, (0.75, 0.50), (0.78, 0.50))
    ax.text(0.5, 0.10, "每个位置只可见其左侧历史，末位表示用于预测下一部电影",
            ha="center", fontsize=7.2, color="#6B7280")


def draw():
    fig, axes = plt.subplots(2, 2, figsize=(7.9, 5.05))
    draw_mlp(axes[0][0])
    draw_cnn(axes[0][1])
    draw_gru(axes[1][0])
    draw_sasrec(axes[1][1])
    fig.tight_layout(h_pad=0.9, w_pad=0.5)
    path = os.path.join(FIG_DIR, "fig2_arch.png")
    fig.savefig(path, dpi=200)
    print("saved:", path)
    return path


if __name__ == "__main__":
    draw()
