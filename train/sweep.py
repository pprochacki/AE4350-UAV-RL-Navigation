""" Sensitivity sweep over one axis. Trains --seeds policies per value, evaluates them
and writes the mean +/- 95% CI to a CSV and an error bar plot.

    python train/sweep.py --axis ent_coef --values 0.0,0.005,0.01 --seeds 3 --timesteps 1000000 --rand-layout --n-obstacles 2
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from simulation.config import EnvConfig
from simulation.env import UAVGateEnv
from evaluate import rollout
from train_ppo import run_training

PPO_AXES = {"ent_coef", "learning_rate", "clip_range"}
SENSOR_AXES = {"n_sec", "d_max", "sigma_of"}
REWARD_AXES = {"w_prog", "w_time", "r_gate"}


def make_conf_hyper(args, axis, value):
    """Put the swept value wherever it belongs, config or hyperparameters."""
    conf = EnvConfig(n_obstacles=args.n_obstacles, rand_layout=args.rand_layout)
    hyper = {}
    if axis in PPO_AXES:
        hyper[axis] = value
    elif axis == "gamma":
        conf.gamma = value
    elif axis == "net_width":
        hyper["net_arch"] = [int(value), int(value)]
    elif axis in SENSOR_AXES:
        setattr(conf.sensor, axis, int(value) if axis == "n_sec" else value)
    elif axis in REWARD_AXES:
        setattr(conf.reward, axis, value)
    elif axis == "n_obstacles":
        conf.n_obstacles = int(value)
    else:
        raise ValueError(f"unknown axis {axis!r}")
    return conf, hyper


def evaluate_run(conf, out, episodes):
    model = PPO.load(str(out / "best_model.zip"))
    vecnorm = VecNormalize.load(str(out / "vecnormalize.pkl"),
                                DummyVecEnv([lambda: UAVGateEnv(conf)]))
    env = UAVGateEnv(conf)
    succ, coll, gates = [], [], []
    for ep in range(episodes):
        _, _, s, c, ng = rollout(model, env, vecnorm, seed=5000 + ep)
        succ.append(s); coll.append(c); gates.append(ng)
    return np.mean(succ), np.mean(coll), np.mean(gates)


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return 0.0
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--axis", required=True)
    parser.add_argument("--values", required=True, help="comma-separated")
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--timesteps", type=int, default=300_000)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-obstacles", type=int, default=EnvConfig().n_obstacles)
    parser.add_argument("--rand-layout", action="store_true")
    args = parser.parse_args()

    values = [float(v) for v in args.values.split(",")]
    base = Path(f"results/checkpoints/sweep_{args.axis}")

    rows = []
    for val in values:
        per_seed = []
        for seed in range(args.seeds):
            conf, hyper = make_conf_hyper(args, args.axis, val)
            out = base / f"{val}_s{seed}"
            run_training(conf, out, args.timesteps, seed=seed,
                         n_envs=args.n_envs, hyper=hyper, verbose=0)
            per_seed.append(evaluate_run(conf, out, args.episodes))
        succ, coll, gates = np.array(per_seed).T
        rows.append((val, succ.mean(), ci95(succ), coll.mean(), ci95(coll),
                     gates.mean(), ci95(gates)))
        print(f"{args.axis}={val}: success={succ.mean():.2f}+/-{ci95(succ):.2f} "
              f"collision={coll.mean():.2f} gates={gates.mean():.2f} (n={args.seeds})")

    figdir = Path("results/figures"); figdir.mkdir(parents=True, exist_ok=True)
    csvpath = figdir / f"sweep_{args.axis}.csv"
    with open(csvpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["value", "success", "success_ci95", "collision", "collision_ci95",
                    "mean_gates", "mean_gates_ci95"])
        w.writerows(rows)

    vals, sm, sci = [r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(vals, sm, yerr=sci, marker="o", capsize=4)
    ax.set_xlabel(args.axis); ax.set_ylabel("success rate")
    ax.set_ylim(-0.05, 1.05); ax.set_title(f"Sensitivity: {args.axis} (n={args.seeds} seeds)")
    fig.tight_layout()
    fig.savefig(figdir / f"sweep_{args.axis}.png", dpi=120)
    print(f"Wrote {csvpath} and sweep_{args.axis}.png")


if __name__ == "__main__":
    main()
