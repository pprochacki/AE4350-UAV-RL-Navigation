import numpy as np


class UAVDynamics:
    # Point mass with linear drag, integrated with semi-implicit Euler.
    def __init__(self, pos_init, conf):
        self.p = np.asarray(pos_init, dtype=float)
        self.v = np.zeros(2)
        self.dt = conf.dt
        self.a_max = conf.a_max
        self.k_drag = conf.k_drag

    def step(self, action):
        a = np.clip(action, -self.a_max, self.a_max)
        self.v = self.v + (a - self.k_drag * self.v) * self.dt
        self.p = self.p + self.v * self.dt
        return self.p, self.v
