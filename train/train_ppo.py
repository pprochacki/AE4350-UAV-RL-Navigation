"""PPO training on UAVGateEnv.

    python train/train_ppo.py --timesteps 1000000 --seed 0
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

from simulation.config import EnvConfig
from simulation.env import UAVGateEnv


class EvalSelectOnSuccess(EvalCallback):
    """Keeps the best model by success rate instead of reward, with reward as tie break."""

    def __init__(self, *args, best_model_dir, **kwargs):
        super().__init__(*args, best_model_save_path=None, **kwargs)
        self.best_model_dir = Path(best_model_dir)
        self.best_success = -1.0
        self.best_reward_at_success = -np.inf

    def _on_step(self):
        keep_going = super()._on_step()
        if self.eval_freq > 0 and self.n_calls % self.eval_freq == 0:
            # this SB3 version has no success rate attribute, so read the buffer
            buf = self._is_success_buffer
            sr = float(np.mean(buf)) if len(buf) > 0 else -1.0
            mr = self.last_mean_reward
            improved = sr > self.best_success or (
                sr == self.best_success and mr > self.best_reward_at_success
            )
            if improved:
                self.best_success, self.best_reward_at_success = sr, mr
                self.model.save(str(self.best_model_dir / "best_model"))
                vecnorm = self.model.get_vec_normalize_env()
                if vecnorm is not None:
                    vecnorm.save(str(self.best_model_dir / "vecnormalize.pkl"))
                if self.verbose:
                    print(f"New best model: success={sr:.2f}, reward={mr:.1f}")
        return keep_going

# PPO hyperparameters, gamma is taken from EnvConfig
LEARNING_RATE = 3e-4
N_STEPS = 2048
BATCH_SIZE = 64
N_EPOCHS = 10
GAE_LAMBDA = 0.95
CLIP_RANGE = 0.2
ENT_COEF = 0.005
NET_ARCH = [64, 64]


def make_env(conf, seed):
    def _init():
        env = Monitor(UAVGateEnv(conf))
        env.reset(seed=seed)
        return env
    return _init


def run_training(conf, out, timesteps, seed=0, n_envs=8, hyper=None, verbose=1):
    """Train one policy. hyper overrides the defaults above, which the sweep uses."""
    hp = dict(learning_rate=LEARNING_RATE, n_steps=N_STEPS, batch_size=BATCH_SIZE,
              n_epochs=N_EPOCHS, gae_lambda=GAE_LAMBDA, clip_range=CLIP_RANGE,
              ent_coef=ENT_COEF, net_arch=list(NET_ARCH))
    if hyper:
        hp.update(hyper)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    env = SubprocVecEnv([make_env(conf, seed + i) for i in range(n_envs)])
    env = VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=10.0)

    eval_env = VecNormalize(
        SubprocVecEnv([make_env(conf, seed + 1000)]),
        norm_obs=True, norm_reward=False, clip_obs=10.0, training=False,
    )
    eval_cb = EvalSelectOnSuccess(
        eval_env, best_model_dir=out, eval_freq=max(1, 25_000 // n_envs),
        n_eval_episodes=30, deterministic=True,
    )

    net_arch = hp.pop("net_arch")
    model = PPO(
        "MlpPolicy", env, gamma=conf.gamma,
        policy_kwargs=dict(net_arch=net_arch),
        tensorboard_log="results/logs", seed=seed, verbose=verbose, **hp,
    )
    model.learn(total_timesteps=timesteps, callback=eval_cb)

    model.save(str(out / "final_model"))
    # the best model already saved its own vecnormalize.pkl, so keep these separate
    env.save(str(out / "vecnormalize_final.pkl"))
    env.close()
    eval_env.close()
    if verbose:
        print(f"Saved to {out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=3_000_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--n-obstacles", type=int, default=EnvConfig().n_obstacles)
    parser.add_argument("--rand-layout", action="store_true")
    parser.add_argument("--out", type=str, default="results/checkpoints/ppo")
    args = parser.parse_args()

    conf = EnvConfig(n_obstacles=args.n_obstacles, rand_layout=args.rand_layout)
    run_training(conf, args.out, args.timesteps, seed=args.seed, n_envs=args.n_envs)


if __name__ == "__main__":
    main()
