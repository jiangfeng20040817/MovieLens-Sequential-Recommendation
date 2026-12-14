# %% [markdown cell:intro]
# # 基于用户评分序列的电影个性化推荐预测
#
# 深度学习课程小组作业 —— MovieLens-Small 序列推荐
#
# 本 Notebook 完整呈现：数据探索 → 序列样本构造 → 四种深度学习模型（MLP / 1D-CNN /
# GRU / 轻量 Transformer-SASRec）→ 训练与评估（AUC、HR@10、NDCG@10、MAP@10）→
# 侧信息融合与 GAN 数据增强的扩展实验。
#
# 说明：cells 由 `src/movierec.py`（percent 格式）拆分生成，`.py` 与 `.ipynb` 内容一致；
# `python src/run_experiments.py` 可一键复现全部实验。

# %% [markdown cell:setup_md]
# ## 0. 环境与全局配置

# %% [cell:config]
"""Global imports, paths and hyper-parameter configuration."""

import json
import math
import os
import random
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

try:  # running as a module (.py)
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
except NameError:  # running inside Jupyter
    PROJECT_ROOT = os.getcwd()

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "ml-latest-small")
FIG_DIR = os.path.join(PROJECT_ROOT, "figures")
RESULT_DIR = os.path.join(PROJECT_ROOT, "results")
for _d in (FIG_DIR, RESULT_DIR):
    os.makedirs(_d, exist_ok=True)

# Use a moderate number of threads: the models are small, more threads only add overhead.
torch.set_num_threads(min(16, os.cpu_count() or 8))
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


@dataclass
class Config:
    """All hyper-parameters in one place so that every run is reproducible."""

    seed: int = 2026
    max_seq_len: int = 30          # maximum history length fed into sequence models
    embed_dim: int = 64            # embedding size for users / items / genres
    batch_size: int = 1024
    epochs: int = 12
    patience: int = 3              # early stopping patience on validation NDCG@10
    lr: float = 1e-3
    weight_decay: float = 1e-5
    dropout: float = 0.2
    num_neg_eval: int = 99         # 1 positive + 99 sampled negatives for ranking metrics
    top_k: int = 10
    device: str = "cpu"
    tag: str = "main"              # result file suffix


def set_seed(seed: int) -> None:
    """Fix every random source so that reported numbers are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# %% [markdown cell:data_md]
# ## 1. 数据读取与探索性分析
#
# `ratings.csv` 是核心文件（userId / movieId / rating / timestamp），
# `movies.csv` 提供题材（genres）侧信息；`tags.csv` 只在讨论中提及，未纳入特征。

# %% [cell:data]
def load_raw(data_dir: str = DATA_DIR):
    """Load the three MovieLens-Small files with explicit dtypes (saves memory)."""
    ratings = pd.read_csv(
        os.path.join(data_dir, "ratings.csv"),
        dtype={"userId": np.int32, "movieId": np.int32, "rating": np.float32,
               "timestamp": np.int64},
    )
    movies = pd.read_csv(os.path.join(data_dir, "movies.csv"))
    tags = pd.read_csv(os.path.join(data_dir, "tags.csv"))
    return ratings, movies, tags


def summarize_dataset(ratings, movies, tags) -> dict:
    """Basic statistics used in the EDA section of the report."""
    per_user = ratings.groupby("userId").size()
    per_item = ratings.groupby("movieId").size()
    stats = {
        "n_ratings": int(len(ratings)),
        "n_users": int(ratings.userId.nunique()),
        "n_items": int(ratings.movieId.nunique()),
        "n_tags": int(len(tags)),
        "sparsity": float(1 - len(ratings) / (ratings.userId.nunique() * ratings.movieId.nunique())),
        "rating_mean": float(ratings.rating.mean()),
        "rating_std": float(ratings.rating.std()),
        "seq_min": int(per_user.min()),
        "seq_max": int(per_user.max()),
        "seq_mean": float(per_user.mean()),
        "seq_median": float(per_user.median()),
        "item_min": int(per_item.min()),
        "item_median": float(per_item.median()),
        "pos_ratio_ge4": float((ratings.rating >= 4).mean()),
        "pos_ratio_lt3": float((ratings.rating < 3).mean()),
    }
    print(f"评分条数 {stats['n_ratings']:,} | 用户 {stats['n_users']} | 电影 {stats['n_items']}")
    print(f"稀疏度 {stats['sparsity']:.4f} | 平均评分 {stats['rating_mean']:.3f} ± {stats['rating_std']:.3f}")
    print(f"用户序列长度 min/median/mean/max = {stats['seq_min']}/{stats['seq_median']:.0f}/"
          f"{stats['seq_mean']:.1f}/{stats['seq_max']}")
    print(f"电影被评次数中位数 {stats['item_median']:.0f}（长尾显著）")
    print(f"评分>=4 占比 {stats['pos_ratio_ge4']:.3f}，<3 占比 {stats['pos_ratio_lt3']:.3f}")
    return stats


def plot_eda(ratings, movies, save_name="fig1_eda.png"):
    """Figure 1: rating distribution, long-tail popularity and sequence lengths."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.4))

    # (a) rating value distribution
    counts = ratings.rating.value_counts().sort_index()
    axes[0].bar(counts.index.astype(str), counts.values, color="#4C72B0", width=0.65)
    axes[0].set_title("(a) 评分值分布")
    axes[0].set_xlabel("rating")
    axes[0].set_ylabel("count")
    for x, v in zip(range(len(counts)), counts.values):
        axes[0].text(x, v + 300, f"{v/len(ratings)*100:.1f}%", ha="center", fontsize=7)

    # (b) long-tail item popularity (log-log)
    per_item = ratings.groupby("movieId").size().sort_values(ascending=False).values
    axes[1].plot(np.arange(1, len(per_item) + 1), per_item, color="#C44E52", lw=1.2)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_title("(b) 电影热度长尾分布")
    axes[1].set_xlabel("电影排名 (log)")
    axes[1].set_ylabel("#ratings (log)")
    axes[1].grid(alpha=0.3)

    # (c) user history length distribution
    per_user = ratings.groupby("userId").size()
    axes[2].hist(per_user.values, bins=50, color="#55A868")
    axes[2].set_title("(c) 用户历史长度分布")
    axes[2].set_xlabel("#ratings per user")
    axes[2].set_ylabel("#users")
    axes[2].axvline(per_user.median(), color="k", ls="--", lw=1,
                    label=f"median={per_user.median():.0f}")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    path = os.path.join(FIG_DIR, save_name)
    fig.savefig(path)
    print("saved:", path)
    return path


# %% [markdown cell:pipe_md]
# ## 2. 序列样本构造
#
# 核心设计（与 SASRec 一族工作一致）：
#
# | 项目 | 设定 |
# |---|---|
# | 排序 | 每个用户按 `timestamp` 升序得到评分序列 |
# | 划分 | 留一法（leave-one-out）：最后 1 个为 test，倒数第 2 个为 valid，其余为 train |
# | 训练样本 | 对每个前缀 `s[:t]` 预测 `s[t]`，前缀左截断到 `max_seq_len` |
# | 负采样 | 每个正样本配 1 个该用户未交互过的随机负样本，BCE 损失 |
# | 评测 | 1 个真实下一部电影 + 99 个未交互负样本，排序后算 HR/NDCG/MAP，分数算 AUC |
#
# 这种"留一法 + 采样负样本"的评测协议使 AUC（逐对分类）与 NDCG@10（列表排序）
# 共享同一批打分结果，两个维度的指标可直接对照。

# %% [cell:pipe]
class SequenceData:
    """Builds item-id sequences, leave-one-out splits and negative samples.

    Item ids are re-mapped to 1..N (0 is reserved for padding), so embedding
    tables can use ``padding_idx=0`` safely.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.ratings, self.movies, self.tags = load_raw()

        # ---- item re-indexing -------------------------------------------------
        item_ids = np.sort(self.ratings.movieId.unique())
        self.item2idx = {int(m): i + 1 for i, m in enumerate(item_ids)}
        self.idx2item = {i + 1: int(m) for i, m in enumerate(item_ids)}
        self.n_items = len(item_ids)
        self.user_ids = np.sort(self.ratings.userId.unique())
        self.user2idx = {int(u): i + 1 for i, u in enumerate(self.user_ids)}
        self.idx2user = {i + 1: int(u) for i, u in enumerate(self.user_ids)}
        self.n_users = len(self.user_ids)

        self.ratings["item_idx"] = self.ratings.movieId.map(self.item2idx).astype(np.int32)
        self.ratings["user_idx"] = self.ratings.userId.map(self.user2idx).astype(np.int32)

        # ---- chronological sequences + leave-one-out split --------------------
        self.sequences = {}
        for u, g in self.ratings.sort_values(["user_idx", "timestamp"], kind="mergesort") \
                                 .groupby("user_idx"):
            self.sequences[int(u)] = g.item_idx.tolist()

        self.train, self.valid, self.test = {}, {}, {}
        for u, seq in self.sequences.items():
            if len(seq) < 5:            # users with too short history are dropped
                continue
            self.train[u] = seq[:-2]
            self.valid[u] = seq[-2]
            self.test[u] = seq[-1]
        self.n_eval_users = len(self.train)

        # item sets used to forbid false negatives during sampling
        self._train_items = {u: set(s) for u, s in self.train.items()}
        self._seen_items = {u: set(s) for u, s in self.sequences.items()}

        self.train_tensors = None
        self.eval_batches = {}
        self.side_info = None

    # ------------------------------------------------------------------ utils
    def sample_negative(self, u: int, rng: np.random.RandomState, forbid: set) -> int:
        """Uniformly sample an item the user never interacted with."""
        while True:
            j = int(rng.randint(1, self.n_items + 1))
            if j not in forbid:
                return j

    def build_train_tensors(self, extra_sequences=None):
        """Flatten every (prefix, next-item) pair into padded tensors.

        Args:
            extra_sequences: optional list of synthetic item-id sequences (GAN
                augmentation). They are expanded into the same prefix/next-item
                format and appended to the real training set.
        """
        L = self.cfg.max_seq_len
        rng = np.random.RandomState(self.cfg.seed)
        users, seqs, targets, negs = [], [], [], []

        def add_sequence(u, seq):
            for t in range(1, len(seq)):
                prefix = seq[max(0, t - L):t]
                padded = [0] * (L - len(prefix)) + prefix
                users.append(u)
                seqs.append(padded)
                targets.append(seq[t])
                negs.append(self.sample_negative(u, rng, self._seen_items[u]))

        for u, seq in self.train.items():
            add_sequence(u, seq)
        n_real = len(users)
        if extra_sequences is not None:
            for u, seq in extra_sequences:
                add_sequence(u, seq)

        self.train_tensors = {
            "users": torch.tensor(users, dtype=torch.long),
            "seqs": torch.tensor(seqs, dtype=torch.long),
            "targets": torch.tensor(targets, dtype=torch.long),
            "negs": torch.tensor(negs, dtype=torch.long),
        }
        self.n_real_train = n_real
        print(f"训练样本 {len(users):,} 条（真实 {n_real:,} + 合成 {len(users) - n_real:,}）"
              f"，序列长度上限 {L}")
        return self.train_tensors

    def build_eval_batches(self, num_neg=None, seed=None):
        """Pre-build the 1+num_neg candidate sets for validation and test."""
        num_neg = num_neg or self.cfg.num_neg_eval
        seed = self.cfg.seed if seed is None else seed
        L = self.cfg.max_seq_len
        for split in ("valid", "test"):
            rng = np.random.RandomState(seed + (1 if split == "valid" else 2))
            users, seqs, cands = [], [], []
            for u in sorted(self.train.keys()):
                history = self.train[u] + ([self.valid[u]] if split == "test" else [])
                prefix = history[-L:]
                padded = [0] * (L - len(prefix)) + prefix
                # negatives must not be items the user already rated (no false negative)
                forbid = self._seen_items[u]
                neg = []
                while len(neg) < num_neg:
                    j = int(rng.randint(1, self.n_items + 1))
                    if j not in forbid and j not in neg:
                        neg.append(j)
                gold = self.test[u] if split == "test" else self.valid[u]
                users.append(u)
                seqs.append(padded)
                cands.append([gold] + neg)        # column 0 is always the positive
            self.eval_batches[split] = {
                "users": torch.tensor(users, dtype=torch.long),
                "seqs": torch.tensor(seqs, dtype=torch.long),
                "cands": torch.tensor(cands, dtype=torch.long),
                "labels": np.concatenate([np.ones((len(users), 1)),
                                          np.zeros((len(users), num_neg))], axis=1),
                "num_neg": num_neg,
            }
            print(f"{split}: {len(users)} 用户 × (1+{num_neg}) 候选")
        return self.eval_batches

    # ------------------------------------------------------- side information
    def build_side_info(self):
        """Genre multi-hot vectors plus train-only rating statistics.

        All statistics are computed on the training portion only, otherwise the
        validation/test targets would leak into the features.
        """
        # ---- genre matrix ----------------------------------------------------
        genres = sorted({g for gs in self.movies.genres.fillna("")
                         for g in gs.split("|") if g})
        self.genres = genres
        g2i = {g: i for i, g in enumerate(genres)}
        G = np.zeros((self.n_items + 1, len(genres)), dtype=np.float32)
        for mid, gs in zip(self.movies.movieId, self.movies.genres.fillna("")):
            idx = self.item2idx.get(int(mid))
            if idx is None:
                continue
            for g in gs.split("|"):
                if g in g2i:
                    G[idx, g2i[g]] = 1.0
        G /= np.maximum(G.sum(1, keepdims=True), 1.0)   # normalise multi-hot

        # ---- rating statistics on the training portion -----------------------
        train_rows = []
        for u in self.train:
            train_rows.extend((u, it) for it in self.train[u])
        # recover ratings for those pairs through a dict lookup
        rate_map = {(r.user_idx, r.item_idx): r.rating
                    for r in self.ratings.itertuples()}
        tr_u = np.array([u for u, _ in train_rows])
        tr_i = np.array([i for _, i in train_rows])
        tr_r = np.array([rate_map[(u, i)] for u, i in train_rows], dtype=np.float32)

        item_cnt = np.zeros(self.n_items + 1, dtype=np.float32)
        item_sum = np.zeros(self.n_items + 1, dtype=np.float32)
        np.add.at(item_cnt, tr_i, 1.0)
        np.add.at(item_sum, tr_i, tr_r)
        item_mean = item_sum / np.maximum(item_cnt, 1.0)
        user_cnt = np.zeros(self.n_users + 1, dtype=np.float32)
        user_sum = np.zeros(self.n_users + 1, dtype=np.float32)
        np.add.at(user_cnt, tr_u, 1.0)
        np.add.at(user_sum, tr_u, tr_r)

        item_stat = np.stack([item_mean / 5.0,
                              np.log1p(item_cnt) / np.log1p(item_cnt.max())], 1)
        user_stat = np.stack([(user_sum / np.maximum(user_cnt, 1.0)) / 5.0,
                              np.log1p(user_cnt) / np.log1p(user_cnt.max())], 1)

        # ---- user genre preference (weighted by liking) ----------------------
        user_pref = np.zeros((self.n_users + 1, len(genres)), dtype=np.float32)
        for u, i, r in zip(tr_u, tr_i, tr_r):
            if r >= 4.0:
                user_pref[u] += G[i] * (r - 3.0)
        user_pref /= np.maximum(np.linalg.norm(user_pref, axis=1, keepdims=True), 1e-6)

        self.side_info = {
            "genre": torch.tensor(G),
            "item_stat": torch.tensor(item_stat),
            "user_stat": torch.tensor(user_stat),
            "user_pref": torch.tensor(user_pref),
        }
        print(f"侧信息构建完成：{len(genres)} 种题材，item_stat/user_stat 各 2 维")
        return self.side_info


# %% [markdown cell:model_md]
# ## 3. 模型定义
#
# 所有模型统一接口 `forward(users, seq, cands) -> (B, C)`，即对一批用户、
# 其历史序列与 C 个候选电影输出打分，便于共用同一套训练/评测代码。
#
# 1. **MLP（NCF 基准）**：用户 ID 与电影 ID 嵌入后拼接，两层 MLP 打分，不使用序列信息；
# 2. **1D-CNN**：把嵌入序列看作 `d × L` 的"特征图"，用多尺度一维卷积提取局部兴趣片段；
# 3. **GRU**：循环网络逐步更新隐状态，最后一个隐状态作为兴趣表示；
# 4. **SASRec-lite**：位置嵌入 + 因果自注意力（单向），最后一位置输出与候选电影做内积。

# %% [cell:model]
class MLPRec(nn.Module):
    """Neural Collaborative Filtering baseline (user-id + item-id embeddings + MLP)."""

    def __init__(self, n_users, n_items, dim=64, dropout=0.2, side=None):
        super().__init__()
        self.user_emb = nn.Embedding(n_users + 1, dim)
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        self.side = side
        self.user_proj = None
        if side is not None:      # fuse user genre preference + activity level
            self.user_proj = nn.Linear(side["user_pref"].shape[1] + side["user_stat"].shape[1],
                                       dim, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, users, seq, cands):
        u = self.user_emb(users)                                   # (B, d)
        if self.user_proj is not None:
            extra = torch.cat([self.side["user_pref"][users],
                               self.side["user_stat"][users]], dim=-1)
            u = u + self.user_proj(extra)
        i = self.item_emb(cands)                                   # (B, C, d)
        x = torch.cat([u.unsqueeze(1).expand(-1, i.size(1), -1), i], dim=-1)
        return self.mlp(x).squeeze(-1)


class CNNRec(nn.Module):
    """1D-CNN over the embedding sequence: multi-scale local interest patterns."""

    def __init__(self, n_users, n_items, dim=64, n_filters=64,
                 kernel_sizes=(1, 2, 3), dropout=0.2, side=None):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        self.item_enc = ItemEncoder(n_items, dim, side) if side is not None else None
        # a shared user embedding is added to every model, so that the only
        # difference between models is *how the sequence is encoded*
        self.user_emb = nn.Embedding(n_users + 1, dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        self.convs = nn.ModuleList([
            nn.Conv1d(dim, n_filters, k, padding=k // 2) for k in kernel_sizes
        ])
        out_dim = n_filters * len(kernel_sizes)
        self.fc = nn.Sequential(
            nn.Linear(out_dim + dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
        )
        self.out = nn.Linear(64, dim)

    def encode(self, seq):
        mask = (seq != 0).float().unsqueeze(-1)
        x = self.item_emb(seq) * mask                 # (B, L, d), padding -> zeros
        if self.item_enc is not None:
            x = self.item_enc(seq) * mask
        h = x.transpose(1, 2)                         # (B, d, L)
        pooled = [F.relu(conv(h)).max(dim=-1).values for conv in self.convs]
        last = x[:, -1, :]                            # most recent interest
        return torch.cat(pooled + [last], dim=-1)

    def forward(self, users, seq, cands):
        h = self.fc(self.encode(seq)) + self.user_emb(users)      # (B, 64)
        i = self.item_emb(cands) if self.item_enc is None else self.item_enc(cands)
        return torch.einsum("bd,bcd->bc", self.out(h), i)


class GRURec(nn.Module):
    """GRU4Rec-style sequential recommender: the final hidden state scores items."""

    def __init__(self, n_users, n_items, dim=64, hidden=64, dropout=0.2, side=None):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.normal_(self.item_emb.weight, std=0.1)
        self.item_enc = ItemEncoder(n_items, dim, side) if side is not None else None
        self.user_emb = nn.Embedding(n_users + 1, dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        self.gru = nn.GRU(dim, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(hidden, dim)

    def encode(self, seq):
        mask = (seq != 0).float().unsqueeze(-1)
        x = (self.item_emb(seq) if self.item_enc is None else self.item_enc(seq)) * mask
        out, h = self.gru(x)
        # take the last *non-padding* step, which is the last position by construction
        return self.proj(self.drop(h[-1]))

    def forward(self, users, seq, cands):
        h = self.encode(seq) + self.user_emb(users)
        i = self.item_emb(cands) if self.item_enc is None else self.item_enc(cands)
        return torch.einsum("bd,bcd->bc", h, i)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention implemented with ``scaled_dot_product_attention``.

    Using SDPA keeps the attention block fast on CPU (no materialised attention
    matrix from ``nn.MultiheadAttention``) while remaining mathematically identical.
    """

    def __init__(self, dim, n_heads, dropout):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads, self.head_dim = n_heads, dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.dropout = dropout

    def forward(self, x, mask):
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0)
        out = out.transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block (self-attention + position-wise FFN)."""

    def __init__(self, dim, n_heads, dropout):
        super().__init__()
        self.attn = CausalSelfAttention(dim, n_heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(dim * 4, dim))
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = x + self.drop(self.attn(self.ln1(x), mask))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x


class SASRec(nn.Module):
    """Light-weight SASRec: causal self-attention over the item sequence."""

    def __init__(self, n_users, n_items, max_len=30, dim=64, n_heads=2, n_layers=2,
                 dropout=0.2, side=None):
        super().__init__()
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.normal_(self.item_emb.weight, std=0.02)
        self.item_enc = ItemEncoder(n_items, dim, side) if side is not None else None
        self.user_emb = nn.Embedding(n_users + 1, dim)
        nn.init.normal_(self.user_emb.weight, std=0.02)
        self.pos_emb = nn.Embedding(max_len, dim)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(dim, n_heads, dropout)
                                     for _ in range(n_layers)])
        self.ln = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        self.max_len = max_len
        # bool mask, True means "allowed to attend"; lower-triangular for causality
        causal = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("causal_mask", causal)

    def encode(self, seq):
        L = seq.size(1)
        mask = (seq != 0).float().unsqueeze(-1)
        x = (self.item_emb(seq) if self.item_enc is None else self.item_enc(seq)) * mask
        x = x * math.sqrt(x.size(-1)) + self.pos_emb.weight[:L].unsqueeze(0)
        x = self.drop(x)
        # combine causality (1,1,L,L) with key padding (B,1,1,L); the identity term
        # keeps every row non-empty, otherwise padded rows would produce NaNs
        eye = torch.eye(L, dtype=torch.bool, device=seq.device)[None, None]
        attn_mask = ((self.causal_mask[:L, :L][None, None]
                      & (seq != 0)[:, None, None, :]) | eye)
        for blk in self.blocks:
            x = blk(x, attn_mask)
        return self.ln(x)

    def forward(self, users, seq, cands):
        # last-step sequence representation + user prior
        h = self.encode(seq)[:, -1] + self.user_emb(users)
        i = self.item_emb(cands) if self.item_enc is None else self.item_enc(cands)
        return torch.einsum("bd,bcd->bc", h, i)


class ItemEncoder(nn.Module):
    """Item representation = id embedding + genre projection + rating statistics.

    This is the multi-feature fusion module used by the ``*_side`` variants.
    """

    def __init__(self, n_items, dim, side):
        super().__init__()
        n_genres = side["genre"].shape[1]
        n_stat = side["item_stat"].shape[1]
        self.id_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        self.genre_proj = nn.Linear(n_genres, dim, bias=False)
        self.stat_proj = nn.Sequential(nn.Linear(n_stat, dim), nn.Tanh(),
                                       nn.Linear(dim, dim))
        self.genre, self.item_stat = side["genre"], side["item_stat"]

    def forward(self, ids):
        return (self.id_emb(ids) + self.genre_proj(self.genre[ids])
                + self.stat_proj(self.item_stat[ids]))


class PopularityModel(nn.Module):
    """Non-learned reference: rank a candidate by how often it appears in training.

    It is not a deep model, but it answers an important sanity question -- do the
    learned models actually beat "just recommend what everybody watched"?
    """

    def __init__(self, counts):
        super().__init__()
        self.register_buffer("score_table", counts)

    def forward(self, users, seq, cands):
        return self.score_table[cands]


def build_model(name: str, data: "SequenceData", cfg: Config, side: bool = False):
    """Factory that keeps every model under the same interface."""
    kw = dict(n_users=data.n_users, n_items=data.n_items, dim=cfg.embed_dim,
              dropout=cfg.dropout)
    side_arg = data.side_info if side else None
    if name == "mlp":
        return MLPRec(side=side_arg, **kw)
    if name == "cnn":
        return CNNRec(side=side_arg, **kw)
    if name == "gru":
        return GRURec(side=side_arg, **kw)
    if name == "sasrec":
        return SASRec(max_len=cfg.max_seq_len, **kw, side=side_arg)
    raise ValueError(f"unknown model: {name}")


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# %% [markdown cell:train_md]
# ## 4. 训练与评测
#
# 损失函数为负采样 BCE：`L = -log σ(s_pos) - log(1 - σ(s_neg))`。
# 每个 epoch 在验证集上计算 NDCG@10，保留最优参数（早停）。
# 最终在测试集上报告 AUC、HR@10、NDCG@10、MAP@10。

# %% [cell:train]
def evaluate(model, batch, k=10):
    """Ranking metrics on pre-built (1 + 99) candidate sets."""
    model.eval()
    with torch.no_grad():
        scores = model(batch["users"], batch["seqs"], batch["cands"]).cpu().numpy()
    labels = batch["labels"]
    auc = float(roc_auc_score(labels.ravel(), scores.ravel()))

    order = np.argsort(-scores, axis=1)
    rank = np.argmax(order == 0, axis=1)              # 0-based rank of the positive
    hit = (rank < k).astype(np.float32)
    ndcg = np.where(hit > 0, 1.0 / np.log2(rank + 2), 0.0)
    ap = np.where(hit > 0, 1.0 / (rank + 1), 0.0)      # only 1 relevant item
    return {
        "AUC": auc,
        f"HR@{k}": float(hit.mean()),
        f"NDCG@{k}": float(ndcg.mean()),
        f"MAP@{k}": float(ap.mean()),
    }


def train_model(model, data, cfg: Config, name="model", verbose=True,
                train_tensors=None, eval_split="valid"):
    """Train with sampled-negative BCE and early stopping on validation NDCG@10."""
    tensors = train_tensors if train_tensors is not None else data.train_tensors
    users, seqs = tensors["users"], tensors["seqs"]
    pos, neg = tensors["targets"], tensors["negs"]
    N = users.size(0)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    best_score, best_state, best_epoch, bad = -1.0, None, -1, 0
    history = {"loss": [], "valid_ndcg": [], "valid_auc": [], "epoch_time": []}
    k = cfg.top_k

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(N)
        total = 0.0
        for start in range(0, N, cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            cands = torch.stack([pos[idx], neg[idx]], dim=1)          # (B, 2)
            logits = model(users[idx], seqs[idx], cands)
            labels = torch.tensor([1.0, 0.0], device=logits.device).expand_as(logits)
            loss = F.binary_cross_entropy_with_logits(logits, labels)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * idx.size(0)
        history["loss"].append(total / N)
        history["epoch_time"].append(time.time() - t0)

        val = evaluate(model, data.eval_batches[eval_split], k)
        history["valid_ndcg"].append(val[f"NDCG@{k}"])
        history["valid_auc"].append(val["AUC"])
        if verbose:
            print(f"[{name}] epoch {epoch:2d} | loss {history['loss'][-1]:.4f} | "
                  f"valid NDCG@{k} {val[f'NDCG@{k}']:.4f} | valid AUC {val['AUC']:.4f} | "
                  f"{history['epoch_time'][-1]:.1f}s")
        if val[f"NDCG@{k}"] > best_score + 1e-4:
            best_score, best_epoch, bad = val[f"NDCG@{k}"], epoch, 0
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                if verbose:
                    print(f"[{name}] early stop at epoch {epoch} (best {best_epoch})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test = evaluate(model, data.eval_batches["test"], k)
    return {"model": model, "history": history, "valid": val,
            "test": test, "best_epoch": best_epoch}


def run_single(name, data, cfg, side=False, tag=None, verbose=True, train_tensors=None):
    """Build, train and test one model; returns a result record."""
    set_seed(cfg.seed)
    model = build_model(name, data, cfg, side=side)
    tag = tag or (name + ("_side" if side else ""))
    t0 = time.time()
    out = train_model(model, data, cfg, name=tag, verbose=verbose,
                      train_tensors=train_tensors)
    elapsed = time.time() - t0
    rec = {
        "tag": tag,
        "model": name,
        "side_info": side,
        "params": count_params(model),
        "train_seconds": round(elapsed, 1),
        "best_epoch": out["best_epoch"],
        **{f"test_{k}": v for k, v in out["test"].items()},
        **{f"valid_{k}": v for k, v in out["valid"].items()},
    }
    print(f"[{tag}] TEST  AUC {rec['test_AUC']:.4f} | HR@10 {rec['test_HR@10']:.4f} | "
          f"NDCG@10 {rec['test_NDCG@10']:.4f} | MAP@10 {rec['test_MAP@10']:.4f} | "
          f"params {rec['params']:,} | {elapsed:.0f}s")
    return rec, out


def prepare(cfg: Config):
    """Stage 1: build splits, training tensors, evaluation batches and side info."""
    set_seed(cfg.seed)
    data = SequenceData(cfg)
    stats = summarize_dataset(data.ratings, data.movies, data.tags)
    data.build_train_tensors()
    data.build_eval_batches()
    data.build_side_info()
    return data, stats


def popularity_baseline(data, cfg: Config):
    """Score candidates by training popularity and evaluate with the same protocol."""
    counts = torch.zeros(data.n_items + 1)
    for u in data.train:
        for it in data.train[u]:
            counts[it] += 1.0
    model = PopularityModel(counts)
    test = evaluate(model, data.eval_batches["test"], cfg.top_k)
    rec = {"tag": "popularity", "model": "popularity", "side_info": False,
           "params": 0, "train_seconds": 0.0, "best_epoch": 0,
           **{f"test_{k}": v for k, v in test.items()}}
    print(f"[popularity] TEST  AUC {rec['test_AUC']:.4f} | HR@10 {rec['test_HR@10']:.4f} | "
          f"NDCG@10 {rec['test_NDCG@10']:.4f} | MAP@10 {rec['test_MAP@10']:.4f}")
    return rec


def train_base_models(data, cfg: Config, names=("mlp", "cnn", "gru", "sasrec")):
    """Stage 2: the popularity reference followed by the four required deep models."""
    results, histories = [popularity_baseline(data, cfg)], {}
    for name in names:
        rec, out = run_single(name, data, cfg)
        results.append(rec)
        histories[name] = out["history"]
    return results, histories


# %% [markdown cell:gan_md]
# ## 5. GAN 合成用户评分序列（数据增强）
#
# 生成器以「用户嵌入 + 噪声」为条件，用 GRU 逐步解码出一个电影 ID 序列
# （Gumbel-Softmax 采样保持可导）；判别器用另一套 GRU 编码序列并判断真伪。
# 训练完成后为每个用户生成一条合成序列，展开成 (前缀, 下一部电影) 样本加入训练集，
# 用于检验合成数据能否缓解序列稀疏问题。

# %% [cell:gan]
class SeqGenerator(nn.Module):
    """Conditional GRU generator: user embedding + noise -> item-id sequence."""

    def __init__(self, n_users, n_items, dim=64, noise=16):
        super().__init__()
        self.user_emb = nn.Embedding(n_users + 1, dim)
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.fc = nn.Linear(dim + noise, dim)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.out = nn.Linear(dim, n_items)

    def forward(self, users, noise, seq_len, tau=1.0, hard=True):
        h = torch.tanh(self.fc(torch.cat([self.user_emb(users), noise], dim=-1)))
        h = h.unsqueeze(0)                                       # (1, B, d) GRU state
        inp = h.transpose(0, 1)                                  # (B, 1, d) first input
        ids = []
        for _ in range(seq_len):
            o, h = self.gru(inp, h)
            logits = self.out(o.squeeze(1))                       # (B, n_items)
            soft = F.gumbel_softmax(logits, tau=tau, hard=hard)   # one-hot, differentiable
            ids.append(soft.argmax(-1) + 1)                       # real item ids 1..N
            inp = (soft @ self.item_emb.weight[1:]).unsqueeze(1)
        return torch.stack(ids, dim=1)


class SeqDiscriminator(nn.Module):
    """GRU encoder + MLP head that classifies a sequence as real or synthetic."""

    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.user_emb = nn.Embedding(n_users + 1, dim)
        self.item_emb = nn.Embedding(n_items + 1, dim, padding_idx=0)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.head = nn.Sequential(nn.Linear(2 * dim, 64), nn.LeakyReLU(0.2),
                                  nn.Linear(64, 1))

    def forward(self, users, seq):
        x = self.item_emb(seq)
        _, h = self.gru(x)
        return self.head(torch.cat([h[-1], self.user_emb(users)], dim=-1)).squeeze(-1)


def build_gan_real_sequences(data: "SequenceData", max_len=20):
    """Real sequences used to train the GAN (last ``max_len`` training items)."""
    users, seqs = [], []
    for u in sorted(data.train):
        s = data.train[u]
        if len(s) < max_len:
            continue
        users.append(u)
        seqs.append(s[-max_len:])
    return torch.tensor(users, dtype=torch.long), torch.tensor(seqs, dtype=torch.long)


def train_gan(data, cfg: Config, epochs=30, batch_size=128, seq_len=20,
              lr=1e-3, verbose=True):
    """Adversarial training loop with one discriminator step per generator step."""
    set_seed(cfg.seed)
    users, real = build_gan_real_sequences(data, max_len=seq_len)
    G = SeqGenerator(data.n_users, data.n_items, dim=cfg.embed_dim)
    D = SeqDiscriminator(data.n_users, data.n_items, dim=cfg.embed_dim)
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    history = {"d_loss": [], "g_loss": []}
    n = users.size(0)

    for epoch in range(1, epochs + 1):
        perm = torch.randperm(n)
        dl, gl, steps = 0.0, 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            u, r = users[idx], real[idx]
            b = u.size(0)

            fake = G(u, torch.randn(b, 16), seq_len, tau=1.0, hard=True).detach()
            d_real = D(u, r)
            d_fake = D(u, fake)
            # one-sided label smoothing stabilises the discriminator
            loss_d = bce(d_real, torch.full_like(d_real, 0.9)) + bce(d_fake, torch.zeros_like(d_fake))
            optD.zero_grad(); loss_d.backward(); optD.step()

            fake = G(u, torch.randn(b, 16), seq_len, tau=1.0, hard=True)
            d_fake = D(u, fake)
            loss_g = bce(d_fake, torch.ones_like(d_fake))
            optG.zero_grad(); loss_g.backward(); optG.step()

            dl += loss_d.item(); gl += loss_g.item(); steps += 1
        history["d_loss"].append(dl / steps)
        history["g_loss"].append(gl / steps)
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"[GAN] epoch {epoch:2d} | D loss {history['d_loss'][-1]:.4f} | "
                  f"G loss {history['g_loss'][-1]:.4f}")
    return G, D, history


@torch.no_grad()
def generate_sequences(G, data, n_per_user=1, seq_len=20, seed=0):
    """Sample synthetic sequences for every user (used as extra training data)."""
    rng = torch.Generator().manual_seed(seed)
    out = []
    for u in sorted(data.train):
        for _ in range(n_per_user):
            ids = G(torch.tensor([u]), torch.randn(1, 16, generator=rng), seq_len,
                    tau=1.0, hard=True)[0].tolist()
            out.append((u, ids))
    return out


def plot_gan(gan_history, save_name="fig5_gan.png"):
    """Figure 5: adversarial losses and the effect of synthetic data."""
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(range(1, len(gan_history["d_loss"]) + 1), gan_history["d_loss"],
            label="D loss", color="#4C72B0")
    ax.plot(range(1, len(gan_history["g_loss"]) + 1), gan_history["g_loss"],
            label="G loss", color="#C44E52")
    ax.set_xlabel("epoch")
    ax.set_ylabel("BCE loss")
    ax.set_title("GAN 对抗训练损失")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, save_name)
    fig.savefig(path)
    print("saved:", path)
    return path


def run_gan_experiment(data, cfg: Config, gan_epochs=25, n_per_user=1):
    """Stage 3 (bonus): train a conditional GAN, then re-train SASRec with its samples."""
    real_tensors = data.train_tensors
    G, D, hist = train_gan(data, cfg, epochs=gan_epochs)
    syn = generate_sequences(G, data, n_per_user=n_per_user, seq_len=20, seed=cfg.seed)

    # how synthetic are the generated sequences?
    flat = [i for _, s in syn for i in s]
    real_flat = [i for u in data.train for i in data.train[u][-20:]]
    gan_stats = {
        "n_synthetic_sequences": len(syn),
        "n_synthetic_items": len(flat),
        "unique_item_ratio": len(set(flat)) / max(len(flat), 1),
        "real_unique_item_ratio": len(set(real_flat)) / max(len(real_flat), 1),
        "top10_coverage": float(np.mean([1.0 if i <= 10 else 0.0 for i in flat])),
    }
    print(f"合成序列 {gan_stats['n_synthetic_sequences']} 条，"
          f"唯一电影占比 {gan_stats['unique_item_ratio']:.3f}"
          f"（真实数据 {gan_stats['real_unique_item_ratio']:.3f}）")

    data.build_train_tensors(extra_sequences=syn)
    rec, out = run_single("sasrec", data, cfg, tag="sasrec_gan")
    data.train_tensors = real_tensors          # restore the clean training set
    return rec, out, hist, gan_stats


# %% [markdown cell:run_md]
# ## 6. 实验主流程
#
# 依次训练 MLP / CNN / GRU / SASRec，再做两个扩展：SASRec + 侧信息、SASRec + GAN 增强，
# 最后绘制对比图并落盘指标。

# %% [cell:run]
MODEL_ZH = {"popularity": "Popularity", "mlp": "MLP (NCF)", "cnn": "1D-CNN",
            "gru": "GRU", "sasrec": "SASRec", "sasrec_side": "SASRec+侧信息",
            "sasrec_gan": "SASRec+GAN"}
MODEL_COLOR = {"mlp": "#4C72B0", "cnn": "#DD8452", "gru": "#55A868",
               "sasrec": "#C44E52", "sasrec_side": "#8172B3",
               "sasrec_gan": "#937860", "popularity": "#8C8C8C"}


def plot_training_curves(histories, save_name="fig3_training.png"):
    """Figure 3: training loss and validation NDCG@10 curves."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for tag, h in histories.items():
        c = MODEL_COLOR.get(tag, "#999999")
        lab = MODEL_ZH.get(tag, tag)
        axes[0].plot(range(1, len(h["loss"]) + 1), h["loss"], marker="o", ms=2.6,
                     lw=1.3, label=lab, color=c)
        axes[1].plot(range(1, len(h["valid_ndcg"]) + 1), h["valid_ndcg"], marker="o",
                     ms=2.6, lw=1.3, label=lab, color=c)
    axes[0].set_title("(a) 训练损失 (BCE)")
    axes[1].set_title("(b) 验证集 NDCG@10")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.2, frameon=False)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, save_name)
    fig.savefig(path)
    print("saved:", path)
    return path


def plot_model_comparison(results, save_name="fig4_compare.png"):
    """Figure 4: grouped bar chart of the four metrics."""
    tags = [r["tag"] for r in results]
    metrics = ["test_AUC", "test_HR@10", "test_NDCG@10", "test_MAP@10"]
    labels = ["AUC", "HR@10", "NDCG@10", "MAP@10"]
    x = np.arange(len(tags))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 3.8))
    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for i, (m, lab) in enumerate(zip(metrics, labels)):
        vals = [r[m] for r in results]
        bars = ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=palette[i])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}",
                    ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("score")
    ax.set_title("不同模型在测试集上的指标对比", pad=34)
    ax.legend(fontsize=8, ncol=4, frameon=False,
              loc="lower center", bbox_to_anchor=(0.5, 1.005))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(FIG_DIR, save_name)
    fig.savefig(path)
    print("saved:", path)
    return path


def save_results(results, stats, cfg: Config, gan_stats=None):
    """Persist metrics as JSON/CSV so that the report can quote exact numbers."""
    payload = {"config": asdict(cfg), "data_stats": stats}
    if gan_stats is not None:
        payload["gan_stats"] = gan_stats
    payload["results"] = results
    with open(os.path.join(RESULT_DIR, f"metrics_{cfg.tag}.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(RESULT_DIR, f"metrics_{cfg.tag}.csv"), index=False)
    cols = ["tag", "test_AUC", "test_HR@10", "test_NDCG@10", "test_MAP@10", "params"]
    print(df[cols].to_string(index=False))
    return df


def run_experiments(cfg: Config = None):
    """Full pipeline: data -> models -> extensions -> figures -> json."""
    cfg = cfg or Config()
    data, stats = prepare(cfg)
    plot_eda(data.ratings, data.movies)

    results, histories = train_base_models(data, cfg)

    # ---- extension 1: side-information fusion --------------------------------
    rec, out = run_single("sasrec", data, cfg, side=True, tag="sasrec_side")
    results.append(rec)
    histories["sasrec_side"] = out["history"]

    # ---- extension 2: GAN data augmentation ----------------------------------
    rec, out, gan_hist, gan_stats = run_gan_experiment(data, cfg)
    results.append(rec)
    histories["sasrec_gan"] = out["history"]
    plot_gan(gan_hist)

    plot_training_curves(histories)
    plot_model_comparison(results)
    save_results(results, stats, cfg, gan_stats)
    return data, results, histories


def main(cfg: Config = None):
    cfg = cfg or Config()
    data, results, _ = run_experiments(cfg)
    print("\n===== 汇总 =====")
    print(pd.DataFrame(results)[["tag", "test_AUC", "test_HR@10",
                                 "test_NDCG@10", "test_MAP@10", "params"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
