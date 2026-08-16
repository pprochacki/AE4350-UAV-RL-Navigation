"""
Draws one layout of the environment.

    python scripts/plot_layout.py --n-obstacles 2 --seed 4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt

from simulation.config import EnvConfig
from simulation.env import UAVGateEnv
from simulation.render import draw_frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-obstacles", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument("--fixed-layout", action="store_true")
    parser.add_argument("--out", type=str, default="rand_layout.png")
    args = parser.parse_args()

    conf = EnvConfig(n_obstacles=args.n_obstacles, rand_layout=not args.fixed_layout)
    env = UAVGateEnv(conf, render_mode="rgb_array")
    env.reset(seed=args.seed)
    # no flow yet since the UAV has not moved, so no rays are drawn
    draw_frame(env)
    env.ax.set_title("Randomised layout" if not args.fixed_layout else "Fixed layout")

    figdir = Path("results/figures")
    figdir.mkdir(parents=True, exist_ok=True)
    env.fig.savefig(figdir / args.out, dpi=120, bbox_inches="tight")
    print(f"Saved layout plot to {figdir / args.out}")


if __name__ == "__main__":
    main()
