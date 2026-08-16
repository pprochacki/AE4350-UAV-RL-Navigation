"""
Plots a trajectory with the optic flow rays drawn on top of it.

    python scripts/analyze_policy.py --path results/checkpoints/ppo_rand \
        --rand-layout --n-obstacles 2
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from simulation.config import EnvConfig
from simulation.env import UAVGateEnv


def step_policy(model, vecnorm, env, obs):
    action, _ = model.predict(vecnorm.normalize_obs(obs.astype(np.float32)), deterministic=True)
    return env.step(action)


def collect(model, vecnorm, env, seed):
    obs, _ = env.reset(seed=seed)
    rec = dict(traj=[env.dyn.p.copy()], OF=[])
    term = trunc = False
    while not (term or trunc):
        rec["OF"].append((env.dyn.p.copy(), env.sensor.OF.copy()))
        obs, _, term, trunc, _ = step_policy(model, vecnorm, env, obs)
        rec["traj"].append(env.dyn.p.copy())
    rec["traj"] = np.array(rec["traj"])
    return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="results/checkpoints/ppo_rand")
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--n-obstacles", type=int, default=EnvConfig().n_obstacles)
    parser.add_argument("--rand-layout", action="store_true")
    args = parser.parse_args()

    path = Path(args.path)
    conf = EnvConfig(n_obstacles=args.n_obstacles, rand_layout=args.rand_layout)
    env = UAVGateEnv(conf)
    vecnorm = VecNormalize.load(str(path / "vecnormalize.pkl"),
                               DummyVecEnv([lambda: UAVGateEnv(conf)]))
    model_file = path / "best_model.zip"
    if not model_file.exists():
        model_file = path / "final_model.zip"
    model = PPO.load(str(model_file))

    rec = collect(model, vecnorm, env, seed=args.seed)
    figdir = Path("results/figures")
    figdir.mkdir(parents=True, exist_ok=True)
    bearings = 2 * np.pi * np.arange(conf.sensor.n_sec) / conf.sensor.n_sec

    fig, ax = plt.subplots(figsize=(6, 6))
    (a, b, _) = env.gate
    ax.plot([a[0], b[0]], [a[1], b[1]], "g-", lw=3, label="gate")
    for c, r in env.obstacles:
        ax.add_patch(plt.Circle(c, r, color="0.5"))
    ax.plot(rec["traj"][:, 0], rec["traj"][:, 1], "b-", lw=1, label="trajectory")
    # rays only at a few points along the path, otherwise it is unreadable
    idx = np.linspace(0, len(rec["OF"]) - 1, 12).astype(int)
    for i in idx:
        p, OF = rec["OF"][i]
        mag = np.clip(np.abs(OF) * 3.0, 0, 1.5)
        for k, br in enumerate(bearings):
            d = np.array([np.cos(br), np.sin(br)]) * mag[k]
            ax.plot([p[0], p[0] + d[0]], [p[1], p[1] + d[1]], "r-", lw=0.6, alpha=0.6)
    ax.plot(*rec["traj"][0], "ko", label="start")
    ax.set_xlim(0, conf.width); ax.set_ylim(0, conf.height); ax.set_aspect("equal")
    ax.legend(); ax.set_title("Trajectory with optic-flow field")
    fig.savefig(figdir / "analysis_flowfield.png", dpi=120)

    print(f"Loaded {model_file.name}; wrote analysis_flowfield.png to {figdir}")


if __name__ == "__main__":
    main()
