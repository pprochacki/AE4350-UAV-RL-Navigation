"""Evaluate a trained PPO policy: run N episodes, print stats, save a trajectory plot.

    python train/evaluate.py --episodes 20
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


def rollout(model, env, vecnorm, seed, ablate="none", reliance=None):
    """
    Run one episode.

    - ablate="mean": set flow inputs to zero after normalization.
    - ablate="raw": set flow inputs to zero before normalization.
    - reliance: if a list is given, store how much actions change without flow.

    Step the base env directly so terminal state is not lost by vec-env auto-reset.
    """
    n_sec = env.conf.sensor.n_sec
    obs, _ = env.reset(seed=seed)
    traj = [env.dyn.p.copy()]
    ret = 0.0
    step_reliance = []
    terminated = truncated = False
    info = {}
    while not (terminated or truncated):
        raw_obs = obs.astype(np.float32)
        if ablate == "raw":
            raw_obs = raw_obs.copy()
            raw_obs[:n_sec] = 0.0
        norm_obs = np.array(vecnorm.normalize_obs(raw_obs), dtype=np.float32)
        if ablate == "mean":
            norm_obs[:n_sec] = 0.0
        action, _ = model.predict(norm_obs, deterministic=True)
        if reliance is not None:
            no_flow = norm_obs.copy()
            no_flow[:n_sec] = 0.0
            action_no_flow, _ = model.predict(no_flow, deterministic=True)
            step_reliance.append(np.linalg.norm(action - action_no_flow) / env.conf.a_max)
        obs, reward, terminated, truncated, info = env.step(action)
        ret += reward
        traj.append(env.dyn.p.copy())
    if reliance is not None and step_reliance:
        reliance.append(float(np.mean(step_reliance)))
    success = info.get("is_success", False)
    collision = env.geo.check_collision(env.dyn.p)
    return np.array(traj), ret, success, collision, env.next_gate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, default="results/checkpoints/ppo")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--n-obstacles", type=int, default=EnvConfig().n_obstacles)
    parser.add_argument("--rand-layout", action="store_true")
    parser.add_argument("--ablate-flow", action="store_true",
                        help="zero the optic flow channels at test time")
    args = parser.parse_args()

    path = Path(args.path)
    conf = EnvConfig(n_obstacles=args.n_obstacles, rand_layout=args.rand_layout)
    env = UAVGateEnv(conf)
    # loaded only for the frozen observation statistics
    vecnorm = VecNormalize.load(str(path / "vecnormalize.pkl"), DummyVecEnv([lambda: UAVGateEnv(conf)]))

    model_file = path / "best_model.zip"
    if not model_file.exists():
        model_file = path / "final_model.zip"
    model = PPO.load(str(model_file))
    print(f"Loaded {model_file.name}")

    returns, successes, collisions, gates = [], [], [], []
    last_traj = None
    for ep in range(args.episodes):
        traj, ret, success, collision, n_gate = rollout(
            model, env, vecnorm, seed=1000 + ep,
            ablate="mean" if args.ablate_flow else "none")
        returns.append(ret)
        successes.append(success)
        collisions.append(collision)
        gates.append(n_gate)
        last_traj = traj

    print(f"episodes:      {args.episodes}")
    print(f"success rate:  {np.mean(successes):.2f}")
    print(f"collision rate:{np.mean(collisions):.2f}")
    print(f"mean gates:    {np.mean(gates):.2f}")
    print(f"return:        {np.mean(returns):.1f} +/- {np.std(returns):.1f}")

    fig, ax = plt.subplots(figsize=(6, 6))
    (a, b, _) = env.gate
    ax.plot([a[0], b[0]], [a[1], b[1]], "g-", lw=3, label="gate")
    for c, r in env.obstacles:
        ax.add_patch(plt.Circle(c, r, color="0.5"))
    ax.plot(last_traj[:, 0], last_traj[:, 1], "b-", label="trajectory")
    ax.plot(*last_traj[0], "ko", label="start")
    ax.set_xlim(0, conf.width)
    ax.set_ylim(0, conf.height)
    ax.set_aspect("equal")
    ax.legend()
    figpath = Path("results/figures")
    figpath.mkdir(parents=True, exist_ok=True)
    fig.savefig(figpath / "trajectory.png", dpi=120)
    print(f"Saved trajectory plot to {figpath / 'trajectory.png'}")


if __name__ == "__main__":
    main()
