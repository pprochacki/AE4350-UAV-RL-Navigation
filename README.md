# Optic Flow UAV Gate Navigation with PPO

AE4350 Bio-inspired Intelligence and Learning for Aerospace Applications course
project by Patryk Prochacki.

A 2D point mass UAV has to fly through a gate while avoiding randomly placed obstacles. It
does not get its own position or the distance to the gate. All it sees is a ring of 20
simulated optic flow sensors, a unit vector pointing at the gate and its own velocity. A PPO
policy from Stable-Baselines3 maps that 24 element observation to a commanded acceleration.

## Setup

Python 3.11.

```bash
pip install -r requirements.txt
```

## Layout

```
simulation/    the environment itself: config, geometry, dynamics, sensor, env, render
train/         training and the sensitivity sweeps
scripts/       evaluation figures and the optic flow ablation
results/       figures and csv results
```

Run everything from the repository root.

## Running it

Train on the fixed calibration layout (one obstacle in the middle), then on the randomised
one with two obstacles:

```bash
python train/train_ppo.py --timesteps 2000000
python train/train_ppo.py --rand-layout --n-obstacles 2 --timesteps 2000000 \
    --out results/checkpoints/ppo_rand
```

Evaluate a trained policy (at least 100 epsiodes recommended).

```bash
python train/evaluate.py --rand-layout --n-obstacles 2 --episodes 100 \
    --path results/checkpoints/ppo_rand
```

Sensitivity sweeps (expensive - 45 trainings for the three axes in the report).

```bash
python train/run_sweeps.py --dry-run     # prints the plan and the step budget first
python train/run_sweeps.py --seeds 5 --timesteps 2000000
```

Figures and the optic flow ablation:

```bash
python scripts/plot_layout.py --n-obstacles 2                    # environment picture
python scripts/plot_trajectories.py --rand-layout --n-obstacles 2 \
    --path results/checkpoints/ppo_rand --seeds 1000,1009,1013,1016
python scripts/analyze_policy.py --rand-layout --n-obstacles 2 \
    --path results/checkpoints/ppo_rand                          # flow field overlay
python scripts/ablation_study.py                                 # needs the ent_coef sweep
```

Training curves: `tensorboard --logdir results/logs`.
