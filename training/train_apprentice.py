"""Expert iteration, apprentice step: train the network to copy SearchBot's moves.

Usage: python training/train_apprentice.py data/exit48 --init models/bc_2p8c/bc.zip --out models/exit48/apprentice.zip
After each epoch: saves a checkpoint, plays it against greedy, and appends the win rate to <out>_eval.csv.
"""
import argparse
import csv
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
warnings.simplefilter("ignore")

import numpy as np
import torch
from sb3_contrib.ppo_mask import MaskablePPO

from env.selfplay import SelfPlayEnv, save_config
from training.imitate import fit
from training.obs_greedy import greedy_from_obs


def _load_shard(args):
    f, delta, N = args
    d = np.load(f)
    x, m, a, q = d["obs"], d["masks"], d["actions"], d["q"]
    if delta is not None:  # greedy's move unless the search's move is clearly better
        g = np.array([greedy_from_obs(x[i], m[i], N) for i in range(len(x))])
        keep = q[np.arange(len(a)), a] - q[np.arange(len(a)), g] > delta
        a = np.where(keep, a, g)
    # One-hot columns as uint8 (4x less memory); the last 4 columns are scalars
    return x[:, :-4].astype(np.uint8), x[:, -4:], m, a, d["value"]


def load(dirs, delta=None, N=8, workers=2, max_shards=None):
    from multiprocessing import Pool
    files = [(f, delta, N) for d in dirs for f in sorted(Path(d).glob("shard_*.npz"))][:max_shards]
    with Pool(workers) as pool:
        parts = pool.map(_load_shard, files, chunksize=8)
    Xb, Xc, M, A, V = (np.concatenate(z) for z in zip(*parts))
    return (Xb, Xc), M, A, V, len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="+", help="data directories (all shards are used)")
    ap.add_argument("--init", help="model to start from (else a fresh network)")
    ap.add_argument("--players", type=int, default=2)
    ap.add_argument("--cards", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--delta", type=float, default=None,
                    help="label = greedy's move unless search's move is better by > DELTA (denoises targets)")
    ap.add_argument("--net", default="256,256", help="hidden layer sizes for a fresh network")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--eval-games", type=int, default=1000, help="games vs greedy after each epoch (0 = skip)")
    ap.add_argument("--max-shards", type=int, help="use only the first N shards (quick tests)")
    ap.add_argument("--out", default="models/exit48/apprentice.zip")
    a = ap.parse_args()
    torch.set_num_threads(a.workers)
    t0 = time.time()

    X, M, A, V, n = load(a.data, a.delta, a.cards, a.workers, a.max_shards)
    print(f"{len(A):,} decisions from {n} shards (labels: {'search' if a.delta is None else f'delta={a.delta}'})", flush=True)
    env = SelfPlayEnv(a.players, a.cards)
    if a.init:
        model = MaskablePPO.load(a.init, env=env, device="cpu")
    else:
        model = MaskablePPO("MlpPolicy", env, policy_kwargs={"net_arch": [int(h) for h in a.net.split(",")]},
                            device="cpu", verbose=0)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)

    def save(ep):  # checkpoint every epoch so progress survives interruptions
        path = Path(a.out).with_name(Path(a.out).stem + f"_ep{ep}.zip")
        for p in (path, Path(a.out)):
            model.save(p)
            save_config(p, {**env.config(), "greedy_jokers": True})  # joker calls aren't in search data
        if a.eval_games:
            from eval_bots import evaluate_parallel
            wins, scores = evaluate_parallel([f"ppo:{path}", "greedy"], a.eval_games, cards=a.cards,
                                             seed0=10_000, workers=a.workers)
            wr = wins[0] / a.eval_games
            ci = 1.96 * np.sqrt(wr * (1 - wr) / a.eval_games)
            print(f"  epoch {ep}: win vs greedy {wr:.1%} ± {ci:.1%}  ({(time.time() - t0) / 60:.0f} min elapsed)", flush=True)
            log = Path(a.out).with_name(Path(a.out).stem + "_eval.csv")
            new = not log.exists()
            with open(log, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["epoch", "win_vs_greedy", "ci95", "mean_score", "greedy_mean_score", "minutes"])
                w.writerow([ep, round(wr, 4), round(ci, 4), round(np.mean(scores[0]), 2), round(np.mean(scores[1]), 2),
                            round((time.time() - t0) / 60, 1)])

    fit(model, X, M, A, V, a.epochs, lr=a.lr, save_each=save)
    print("saved", a.out)


if __name__ == "__main__":
    main()
