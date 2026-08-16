"""
Compares normal flight against zeroing the flow after normalising (mean) and before it (raw), and
measures how much the action changes without the flow.

    python scripts/ablation_study.py
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from evaluate import rollout
from sweep import ci95
from simulation.config import EnvConfig
from simulation.env import UAVGateEnv


def run_condition(model, env, vecnorm, episodes, seed0, ablate, want_reliance=False):
    succ, coll = [], []
    reliance = [] if want_reliance else None
    for ep in range(episodes):
        _, _, s, c, _ = rollout(model, env, vecnorm, seed=seed0 + ep,
                                ablate=ablate, reliance=reliance)
        succ.append(s)
        coll.append(c)
    return np.array(succ, dtype=float), np.array(coll, dtype=float), reliance


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", type=str,
                        default="results/checkpoints/sweep_ent_coef")
    parser.add_argument("--value", type=str, default="0.005")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--per-seed-episodes", type=int, default=50)
    parser.add_argument("--eval-seed0", type=int, default=5000)
    parser.add_argument("--n-obstacles", type=int, default=2)
    args = parser.parse_args()

    conf = EnvConfig(n_obstacles=args.n_obstacles, rand_layout=True)
    n_short = args.per_seed_episodes

    rows = []
    head_norm_s, head_norm_c, head_abl_s, head_abl_c = [], [], [], []
    for sd in range(args.seeds):
        path = Path(args.checkpoints) / f"{args.value}_s{sd}"
        model = PPO.load(str(path / "best_model.zip"))
        vecnorm = VecNormalize.load(str(path / "vecnormalize.pkl"),
                                    DummyVecEnv([lambda: UAVGateEnv(conf)]))
        env = UAVGateEnv(conf)

        ns, nc, rel = run_condition(model, env, vecnorm, args.episodes,
                                    args.eval_seed0, "none", want_reliance=True)
        ms, mc, _ = run_condition(model, env, vecnorm, args.episodes,
                                  args.eval_seed0, "mean")
        rs, _, _ = run_condition(model, env, vecnorm, n_short, args.eval_seed0, "raw")

        head_norm_s.append(ns.mean()); head_norm_c.append(nc.mean())
        head_abl_s.append(ms.mean()); head_abl_c.append(mc.mean())
        # the per seed table reuses the first episodes of the run above
        seed_rel = float(np.mean(rel[:n_short]))
        rows.append((sd, ns[:n_short].mean(), ms[:n_short].mean(), rs.mean(), seed_rel))
        print(f"seed {sd}: normal={ns[:n_short].mean():.2f} mean-ablate={ms[:n_short].mean():.2f} "
              f"raw-zero={rs.mean():.2f} reliance={seed_rel:.2f}")

    figdir = Path("results/figures")
    figdir.mkdir(parents=True, exist_ok=True)

    with open(figdir / "headline_multiseed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["condition", "success", "success_ci95", "collision", "collision_ci95"])
        w.writerow(["normal", np.mean(head_norm_s), ci95(head_norm_s),
                    np.mean(head_norm_c), ci95(head_norm_c)])
        w.writerow(["flow_ablated", np.mean(head_abl_s), ci95(head_abl_s),
                    np.mean(head_abl_c), ci95(head_abl_c)])

    with open(figdir / "ablation_per_seed.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "normal", "mean_ablate", "raw_zero", "flow_reliance"])
        w.writerows(rows)

    print(f"\nheadline over {args.seeds} seeds, {args.episodes} episodes each")
    print(f"  normal       success={np.mean(head_norm_s):.3f} +/- {ci95(head_norm_s):.3f} "
          f"collision={np.mean(head_norm_c):.3f} +/- {ci95(head_norm_c):.3f}")
    print(f"  flow ablated success={np.mean(head_abl_s):.3f} +/- {ci95(head_abl_s):.3f} "
          f"collision={np.mean(head_abl_c):.3f} +/- {ci95(head_abl_c):.3f}")
    print(f"Wrote headline_multiseed.csv and ablation_per_seed.csv to {figdir}")


if __name__ == "__main__":
    main()
