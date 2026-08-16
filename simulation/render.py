import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


def draw_frame(env):
    if env.fig is None:
        env.fig, env.ax = plt.subplots(figsize=(6, 6))
        if env.render_mode == "human":
            plt.ion()
            plt.show()

    ax = env.ax
    ax.clear()
    xmin, ymin, xmax, ymax = env.bounds
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")

    for c, rad in env.obstacles:
        ax.add_patch(Circle(c, rad, color="0.5"))

    a, b, _normal = env.gate
    ax.plot([a[0], b[0]], [a[1], b[1]], color="green", lw=3)
    ax.plot(*env.start, "x", color="tab:blue")

    p, v = env.dyn.p, env.dyn.v
    _draw_flow(ax, env, p)
    ax.plot(*p, "o", color="red")
    ax.arrow(p[0], p[1], v[0], v[1], head_width=0.3, color="red")

    return _blit(env)


def _draw_flow(ax, env, p):
    for i in range(env.sensor.n_sec):
        bearing = 2 * np.pi * i / env.sensor.n_sec
        hit = env.geo.ray_cast(p, bearing, env.sensor.d_max)
        if hit is None:
            continue
        q, _D = hit
        alpha = min(abs(env.sensor.OF[i]) * 5, 1.0)
        ax.plot([p[0], q[0]], [p[1], q[1]], color="orange", alpha=alpha, lw=1)


def _blit(env):
    env.fig.canvas.draw()
    if env.render_mode == "human":
        plt.pause(1.0 / env.metadata["render_fps"])
        return None
    buf = np.frombuffer(env.fig.canvas.buffer_rgba(), dtype=np.uint8)
    w, h = env.fig.canvas.get_width_height()
    scale = int(round(np.sqrt((buf.size // 4) / (w * h))))
    return buf.reshape(h * scale, w * scale, 4)[..., :3]
