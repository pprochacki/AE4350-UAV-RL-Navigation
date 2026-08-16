import numpy as np


class SensorDetection:
    # Ring of n_sec optic flow sectors around the UAV, raw - squash later
    def __init__(self, conf, geo, rng=None):
        self.n_sec = conf.n_sec
        self.d_max = conf.d_max
        self.sigma_of = conf.sigma_of
        self.squash = conf.squash
        self.geo = geo
        self.rng = rng if rng is not None else np.random.default_rng()
        self.OF = np.zeros(self.n_sec)

    def sensor_loop(self, p, v):
        self.OF[:] = 0.0
        for i in range(self.n_sec):
            bearing = 2 * np.pi * i / self.n_sec
            hit = self.geo.ray_cast(p, bearing, self.d_max)
            if hit is None:
                continue
            q, D = hit
            r_x = q[0] - p[0]
            r_y = q[1] - p[1]
            self.OF[i] = (r_x * v[1] - r_y * v[0]) / D**2

        if self.sigma_of > 0:
            self.OF += self.rng.normal(0.0, self.sigma_of, self.n_sec)

        return self.OF

    def squashed_flow(self):
        #The 1/D scaling makes the raw flow span orders of magnitude so squash it
        #before it goes into the observation.
        if self.squash == "tanh":
            return np.tanh(self.OF)
        return self.OF
