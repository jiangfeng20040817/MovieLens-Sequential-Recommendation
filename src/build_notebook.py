"""Build the Jupyter notebook from ``src/movierec.py`` (percent-format source).

The .py module and the .ipynb notebook therefore always contain exactly the same
code; only the narrative/driver cells are added here, so the notebook can be
executed end-to-end and reproduces the numbers reported in the paper.

Usage:  python src/build_notebook.py
"""

import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src", "movierec.py")
OUT = os.path.join(ROOT, "notebooks", "MovieRec_DeepLearning.ipynb")

HEADER = re.compile(r"^# %%\s*(?:\[(?P<meta>[^\]]*)\])?\s*$", re.M)


def split_cells(text):
    """Split a percent-format script into (cell_id, is_markdown, source) tuples."""
    chunks = HEADER.split(text)
    cells = []
    # re.findall-free manual split to keep the metadata of every marker
    pos = [(m.start(), m.end(), m.group("meta") or "") for m in HEADER.finditer(text)]
    for i, (start, end, meta) in enumerate(pos):
        body_end = pos[i + 1][0] if i + 1 < len(pos) else len(text)
        body = text[end:body_end].strip("\n")
        markdown = meta.startswith("markdown")
        cell_id = meta.split("cell:")[-1].strip() if "cell:" in meta else f"c{i}"
        if markdown:
            lines = []
            for line in body.splitlines():
                lines.append(re.sub(r"^#\s?", "", line))
            body = "\n".join(lines).strip()
        if body:
            cells.append((cell_id, markdown, body))
    return cells


# --------------------------------------------------------------------------- #
# Driver cells: they call the functions defined in the module, so the notebook
# reads as a continuous experiment log instead of a wall of definitions.
# --------------------------------------------------------------------------- #
DRIVER = {}

DRIVER["data"] = [
    ("md", """### 1.1 数据概况与分布

读取三份原始文件后先看基本统计量。MovieLens-Small 的用户历史长度中位数为 70，
但电影热度极度长尾（被评次数中位数仅 3 次），这意味着**大多数候选电影只有极少的
训练信号**，也是序列模型比纯 ID 交互模型更有优势的原因之一。"""),
    ("code", """ratings, movies, tags = load_raw()
stats = summarize_dataset(ratings, movies, tags)
plot_eda(ratings, movies)

from IPython.display import Image, display
display(Image(filename=os.path.join(FIG_DIR, "fig1_eda.png"), width=980))"""),
]

DRIVER["pipe"] = [
    ("md", """### 2.1 构造序列数据与评测候选集

下面构建训练张量（约 9.9 万条「前缀 → 下一部电影」样本）、验证/测试各 610 个
1+99 的候选集，以及题材 / 评分统计侧信息。"""),
    ("code", """cfg = Config()
data = SequenceData(cfg)
data.build_train_tensors()
data.build_eval_batches()
data.build_side_info()

# 抽查一个用户，确认序列按时间升序、留一法切分正确
u = sorted(data.train)[0]
print("用户", u, "训练序列长度", len(data.train[u]))
print("前 15 部（item_idx）:", data.train[u][:15])
print("倒数第二部（valid）:", data.valid[u], "| 最后一部（test）:", data.test[u])
print("对应原始 movieId:", [data.idx2item[i] for i in data.train[u][:5]])
print("genre 矩阵形状:", tuple(data.side_info["genre"].shape))"""),
]

DRIVER["model"] = [
    ("md", """### 3.1 四个模型的参数量与输出形状

四个模型完全共享输入输出接口：输入用户 / 历史序列 / 候选列表，输出 `(B, C)` 打分。
参数量都在 60~80 万量级，保证比较公平。"""),
    ("code", """probe_u = torch.tensor([1, 2, 3])
probe_seq = data.eval_batches["test"]["seqs"][:3]
probe_c = data.eval_batches["test"]["cands"][:3, :5]
for name in ["mlp", "cnn", "gru", "sasrec"]:
    m = build_model(name, data, cfg)
    out = m(probe_u, probe_seq, probe_c)
    print(f"{name:7s} 参数量 {count_params(m):>9,} | 输出 {tuple(out.shape)}")"""),
]

DRIVER["train"] = [
    ("md", """### 4.1 训练四个基础模型

每个模型训练至多 12 个 epoch，按验证集 NDCG@10 早停（patience=3）并回滚到最优参数。"""),
    ("code", """results, histories = train_base_models(data, cfg)

import pandas as pd
pd.DataFrame(results)[["tag", "test_AUC", "test_HR@10", "test_NDCG@10",
                       "test_MAP@10", "train_seconds"]]"""),
]

DRIVER["gan"] = [
    ("md", """### 5.1 训练 GAN 并用合成序列增强 SASRec

GAN 在 20 步长的真实序列上训练 25 个 epoch。生成序列展开成 (前缀, 下一部电影) 样本后
追加到训练集（约 +9 千条），再用**完全相同**的超参数重训 SASRec，以隔离数据增强的
净效应。"""),
    ("code", """rec_gan, out_gan, gan_hist, gan_stats = run_gan_experiment(data, cfg)
plot_gan(gan_hist)
display(Image(filename=os.path.join(FIG_DIR, "fig5_gan.png"), width=520))
print(gan_stats)"""),
]

DRIVER["run"] = [
    ("md", """### 6.1 扩展实验：侧信息融合（题材 + 评分统计）

把电影的 20 维题材向量与 2 维评分统计投影后加到 ID 嵌入上，同时把用户的题材偏好与
活跃度投影后加到用户表示上，其余结构与 SASRec 完全一致，用于观察侧信息的边际收益。"""),
    ("code", """rec_side, out_side = run_single("sasrec", data, cfg, side=True, tag="sasrec_side")
results.append(rec_side)
histories["sasrec_side"] = out_side["history"]"""),
    ("md", """### 6.2 结果汇总与可视化"""),
    ("code", """results.append(rec_gan)
histories["sasrec_gan"] = out_gan["history"]

plot_training_curves(histories)
plot_model_comparison(results)
save_results(results, stats, cfg, gan_stats)

display(Image(filename=os.path.join(FIG_DIR, "fig3_training.png"), width=980))
display(Image(filename=os.path.join(FIG_DIR, "fig4_compare.png"), width=980))"""),
]

def build():
    with open(SRC, encoding="utf-8") as f:
        text = f.read()
    cells = split_cells(text)

    nb_cells = []
    for cell_id, is_md, body in cells:
        if is_md:
            nb_cells.append({"cell_type": "markdown", "metadata": {},
                             "source": body.splitlines(keepends=True)})
        else:
            nb_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                             "outputs": [],
                             "source": body.splitlines(keepends=True)})
        drivers = DRIVER.get(cell_id, [])
        for kind, src in drivers:
            if kind == "md":
                nb_cells.append({"cell_type": "markdown", "metadata": {},
                                 "source": src.splitlines(keepends=True)})
            else:
                nb_cells.append({"cell_type": "code", "metadata": {},
                                 "execution_count": None, "outputs": [],
                                 "source": src.splitlines(keepends=True)})

    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"wrote {OUT} with {len(nb_cells)} cells")


if __name__ == "__main__":
    build()
