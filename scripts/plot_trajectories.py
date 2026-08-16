"""
Saves one trajectory plot per evaluation seed given.

    python scripts/plot_trajectories.py --path results/checkpoints/ppo_rand \
        --rand-layout --n-obstacles 2 --seeds 1000,1009,1013,1016
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))

import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from evaluate import rollout
from simulation.config import EnvConfig
from simulation.env import UAVGateEnv


def outcome_name(success, collision):
    if success:
        return "success"
    if collision:
        return "collision"
    # ran out of time, whether it stalled or was just slow has to be seen on the plot
    return "timeout"


def plot_one(traj, env, conf, label, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    (a, b, _) = env.gate
    ax.plot([a[0], b[0]], [a[1], b[1]], "g-", lw=3, label="gate")
    for c, r in env.obstacles:
        ax.add_patch(plt.Circle(c, r, color="0.5"))
    ax.plot(traj[:, 0], traj[:, 1], "b-", lw=1.2, label="trajectory")
    ax.plot(*traj[0], "ko", label="start")
    ax.plot(*traj[-1], "rx", markersize=9, label="end")
    ax.set_xlim(0, conf.width)
    ax.set_ylim(0, conf.height)
    ax.set_aspect("equal")
    ax.set_title(label)
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="results/checkpoints/ppo_rand")
    parser.add_argument("--seeds", type=str, default="1000,1009,1013,1016")
    parser.add_argument("--n-obstacles", type=int, default=EnvConfig().n_obstacles)
    parser.add_argument("--rand-layout", action="store_true")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    path = Path(args.path)
    conf = EnvConfig(n_obstacles=args.n_obstacles, rand_layout=args.rand_layout)
    env = UAVGateEnv(conf)
    vecnorm = VecNormalize.load(str(path / "vecnormalize.pkl"),
                                DummyVecEnv([lambda: UAVGateEnv(conf)]))
    model_file = path / "best_model.zip"
    if not model_file.exists():
        model_file = path / "final_model.zip"
    model = PPO.load(str(model_file))

    figdir = Path("results/figures")
    figdir.mkdir(parents=True, exist_ok=True)
    tag = f"o{args.n_obstacles}"
    for seed in seeds:
        traj, ret, success, collision, n_gate = rollout(model, env, vecnorm, seed=seed)
        name = outcome_name(success, collision)
        out = figdir / f"trajectory_seed{seed}_{tag}_{name}.png"
        plot_one(traj, env, conf, f"seed {seed}, {name}", out)
        print(f"seed {seed:<6} {name:<10} gates={n_gate}  return={ret:7.1f}  -> {out.name}")


if __name__ == "__main__":
    main()
