# Sequential Movie Recommendation with Deep Learning

A PyTorch re-implementation and empirical comparison of four deep learning models for
**next-item movie recommendation** on MovieLens-Small, plus two extensions: side-information
fusion and conditional-GAN data augmentation.

The task is to model the evolution of a user's taste from their rating history and to rank the
movies the user is most likely to watch next. All models are trained with sampled-negative BCE
and evaluated with four metrics: **AUC**, **HR@10**, **NDCG@10** and **MAP@10**.

---

## Highlights

* **Four models, one interface.** Neural collaborative filtering (MLP), 1D-CNN, GRU4Rec and a
  light SASRec all expose `forward(users, seq, candidates) -> (B, C)`, so training, early
  stopping and evaluation are shared line-for-line.
* **Two evaluation views on the same scores.** Leave-one-out next-item prediction with
  `1 + 99` sampled candidates: the ranking metrics read the ordered list while AUC reads the
  same scores as a binary classifier, keeping the two dimensions directly comparable.
* **Two bonus extensions.** (i) genre + rating-statistics feature fusion; (ii) a conditional
  GRU-GAN that synthesises user rating sequences and is used as extra training data.
* **Deterministic.** A single seed reproduces every number in the report byte-for-byte.
* **Notebook + modules.** `notebooks/MovieRec_DeepLearning.ipynb` walks through the whole
  pipeline; `src/movierec.py` is the importable version of exactly the same code.

---

## Dataset

[MovieLens-Small](https://grouplens.org/datasets/movielens/latest/) (`ml-latest-small`):

| file | rows | fields |
|---|---|---|
| `ratings.csv` | 100,836 | `userId, movieId, rating, timestamp` |
| `movies.csv` | 9,742 | `movieId, title, genres` |
| `tags.csv` | 3,683 | `userId, movieId, tag, timestamp` |

610 users, 9,724 rated movies, 98.3 % sparse. Histories are sorted by `timestamp`; the last
interaction is the test target, the second-to-last is used for validation, everything before is
training data.

Place the three CSV files in `data/ml-latest-small/`.

---

## Results (test set, seed 2026)

| model | AUC | HR@10 | NDCG@10 | MAP@10 | params |
|---|---|---|---|---|---|
| Popularity (non-learned baseline) | 0.8308 | 0.6115 | 0.3614 | 0.2851 | — |
| MLP (NCF) | 0.8489 | 0.5885 | 0.3464 | 0.2723 | 686,337 |
| 1D-CNN | 0.8521 | 0.5984 | 0.3359 | 0.2551 | 731,584 |
| GRU | 0.8549 | 0.6016 | 0.3471 | 0.2694 | 690,624 |
| SASRec | 0.8839 | 0.6574 | 0.4043 | 0.3256 | 763,520 |
| SASRec + side info | 0.9112 | 0.7262 | 0.4791 | 0.4020 | 1,391,552 |
| SASRec + GAN augmentation | 0.8886 | 0.6525 | 0.4111 | 0.3361 | 763,520 |

1+99 sampled-candidate protocol, 610 test users. `popularity` ranks candidates by their
training frequency — it is *not* a deep model, but it is a surprisingly strong reference under
sampled evaluation, and the fact that only SASRec clears it is discussed in the report.

Key takeaways:

* **SASRec is the best of the four required models** (NDCG@10 `0.4043`, +16.7 % over MLP) and
  the only one that beats the popularity baseline — attention over the whole history beats both
  a fixed-size GRU state and a pooling-based CNN.
* **Side-information fusion is the largest single win** (+18.5 % NDCG@10): genre vectors and
  training-only rating statistics give long-tail movies a usable prior.
* **GAN augmentation is marginal** (+1.7 % NDCG@10, within seed noise); the discriminator
  overwhelms the generator, so synthetic sequences are close to uniform sampling.

---

## Project structure

```
.
├── data/ml-latest-small/       # ratings.csv, movies.csv, tags.csv
├── notebooks/
│   └── MovieRec_DeepLearning.ipynb   # full pipeline, executed end-to-end
├── src/
│   ├── movierec.py             # data pipeline, models, training, evaluation, GAN
│   ├── run_experiments.py      # CLI entry point (single run or multi-seed)
│   ├── build_notebook.py       # regenerates the .ipynb from movierec.py
│   └── plot_arch.py            # architecture schematic (Figure 2)
├── figures/                    # generated figures
├── results/                    # metrics json/csv and run logs
└── report/                     # the written report (.docx)
```

---

## Quick start

```bash
pip install -r requirements.txt

# full pipeline: 4 models + 2 extensions, writes figures/ and results/  (~25 min on CPU)
python src/run_experiments.py

# three independent repeats, reports mean ± std
python src/run_experiments.py --seeds 3

# quick smoke test
python src/run_experiments.py --epochs 2

# the notebook
jupyter notebook notebooks/MovieRec_DeepLearning.ipynb
```

---

## Method

### 1. Sequence construction

For every user the rating history is sorted chronologically and cut by leave-one-out:

```
s = [i1, i2, ..., i_{n-2}]  train   ->  prefix -> next-item pairs
    i_{n-1}                 valid
    i_n                     test
```

Each training sample is a left-truncated prefix (`max_seq_len = 30`) plus one uniformly sampled
negative the user never rated. Loss:

```
L = - log σ(s_pos) - log(1 - σ(s_neg))
```

### 2. Models

| model | representation of interest | scoring |
|---|---|---|
| MLP / NCF | user embedding only (no sequence) | concat → `128 → 64` MLP |
| 1D-CNN | multi-scale `Conv1d(k=1,2,3)` + global max-pool + last item | FC → dot with item embedding |
| GRU | last hidden state of a GRU over the embedding sequence | linear → dot |
| SASRec | causal self-attention, 2 layers × 2 heads, position embeddings | last position → dot |

### 3. Evaluation protocol

For each test user, the ground-truth next movie is mixed with 99 movies the user never rated;
models score all 100 candidates.

* `HR@10` — share of users whose target is in the top 10
* `NDCG@10` — `1 / log2(rank + 1)`, averaged over users (one relevant item ⇒ IDCG = 1)
* `MAP@10` — `1 / rank` for a hit inside the top 10
* `AUC` — area under the ROC curve over all 61,000 user-movie pairs

### 4. Extensions

* **Side-information fusion** — item representation becomes `id_emb + W_g·genre + MLP(stat)`,
  user representation becomes `user_emb + W_u·[genre_preference, activity]`. Statistics are
  computed on the training portion only to avoid leakage.
* **GAN augmentation** — a conditional GRU generator (user embedding + noise → 20-step item
  sequence, Gumbel-Softmax sampling) is trained against a GRU discriminator; the synthetic
  sequences are expanded into `(prefix, next-item)` pairs and appended to the training set
  before re-training SASRec with identical hyper-parameters.

---

## Reproducibility

* Python 3.13, PyTorch 2.15 (CPU), NumPy 2.5, scikit-learn 1.9.
* All randomness (Python, NumPy, PyTorch, negative sampling) is seeded from `Config.seed`.
* Reported run: 32-core CPU, ~25 minutes end-to-end. GPU is not required.

## References

1. He et al. *Neural Collaborative Filtering.* WWW 2017.
2. Hidasi et al. *Session-based Recommendations with Recurrent Neural Networks.* ICLR 2016.
3. Kang & McAuley. *Self-Attentive Sequential Recommendation.* ICDM 2018.
4. Yu et al. *SeqGAN: Sequence Generative Adversarial Nets with Policy Gradient.* AAAI 2017.
5. Harper & Konstan. *The MovieLens Datasets: History and Context.* ACM TiiS 2015.

## License

Released for course-work purposes; the MovieLens data follows its own
[terms of use](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html).
