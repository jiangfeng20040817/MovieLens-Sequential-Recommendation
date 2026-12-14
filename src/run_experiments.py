"""Command-line entry point: reproduces every experiment reported in the paper.

Usage
-----
    python src/run_experiments.py                 # full pipeline (~25 min on CPU)
    python src/run_experiments.py --seeds 3       # 3 independent repeats (mean +- std)
    python src/run_experiments.py --epochs 2      # quick smoke test

Outputs
-------
    figures/fig1_eda.png, fig3_training.png, fig4_compare.png, fig5_gan.png
    results/metrics_main.json / .csv
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from movierec import Config, RESULT_DIR, main as run_main, run_experiments


def repeated(seeds=3, cfg: Config = None):
    """Run the whole pipeline under several seeds and report mean +- std."""
    cfg = cfg or Config()
    rows = []
    for i in range(seeds):
        cfg.seed = 2026 + i
        cfg.tag = f"seed{cfg.seed}"
        _, results, _ = run_experiments(cfg)
        rows.extend(results)
    df = pd.DataFrame(rows)
    agg = df.groupby("tag")[["test_AUC", "test_HR@10", "test_NDCG@10", "test_MAP@10"]] \
            .agg(["mean", "std"])
    agg.columns = [f"{m}_{s}" for m, s in agg.columns]
    path = os.path.join(RESULT_DIR, f"metrics_repeated_{seeds}seeds.csv")
    agg.round(4).to_csv(path)
    print(agg.round(4).to_string())
    print("saved:", path)
    return agg


def cli():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=1,
                   help="number of independent repeats (1 = single seeded run)")
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--max-seq-len", type=int, default=Config.max_seq_len)
    args = p.parse_args()

    cfg = Config(epochs=args.epochs, max_seq_len=args.max_seq_len)
    if args.seeds > 1:
        repeated(args.seeds, cfg)
    else:
        run_main(cfg)


if __name__ == "__main__":
    cli()
