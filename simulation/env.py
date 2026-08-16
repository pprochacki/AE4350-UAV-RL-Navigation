import gymnasium as gym
import numpy as np

from .dynamics import UAVDynamics
from .geometry import EnvGeometryHelper
from .sensor import SensorDetection


class UAVGateEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, conf, render_mode=None):
        super().__init__()
        self.conf = conf
        self.bounds = [0, 0, conf.width, conf.height]

        n_obs = conf.sensor.n_sec + 4  # optic flow + beacon + velocity
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(n_obs,), dtype=np.float32)
        self.action_space = gym.spaces.Box(low=-conf.a_max, high=conf.a_max, shape=(2,), dtype=np.float32)

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode
        self.fig = None
        self.ax = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.start, self.gate, self.gate_center, obstacles = self.buildLayout()
        if self.conf.rand_layout:
            xmin, ymin, xmax, ymax = self.bounds
            r = self.conf.obs_radius
            m = r + 0.5
            gate_clear = r + self.conf.gate_width / 2 + 0.5
            obstacles = []
            for _ in range(self.conf.n_obstacles):
                for _try in range(100):
                    c = self.np_random.uniform([xmin+m, ymin+m], [xmax-m, ymax-m])
                    # Reject obstacles on top of the start or blocking the gate opening.
                    if np.hypot(*(c-self.start)) < r + 1.0:
                        continue
                    if np.hypot(*(c-self.gate_center)) < gate_clear:
                        continue
                    if any(np.hypot(*(c-c2)) < 2*r+0.5 for c2, _ in obstacles):
                        continue
                    obstacles.append((c, r))
                    break

        self.obstacles = obstacles
        self.geo = EnvGeometryHelper(self.obstacles, self.bounds, self.gate)
        self.sensor = SensorDetection(self.conf.sensor, self.geo, rng=self.np_random)
        self.dyn = UAVDynamics(self.start, self.conf)
        self.next_gate = 0
        self.t = 0
        self.p_prev = self.dyn.p.copy()
        self.phi_prev = self.phi_pot()
        return self.get_obs(), {}

    def get_obs(self):
        self.sensor.sensor_loop(self.dyn.p, self.dyn.v)
        of_squashed = self.sensor.squashed_flow()
        beacon = self.gate_center - self.dyn.p
        beacon = beacon / (np.linalg.norm(beacon) + 1e-8)  # bearing only, no distance
        obs = np.concatenate([of_squashed, beacon, self.dyn.v])
        return obs.astype(np.float32)

    def buildLayout(self):
        width = self.conf.width
        height = self.conf.height

        start = np.array([2.0, height/2])
        gate_center = np.array([width-3.0, height/2])
        gate_half = self.conf.gate_width / 2
        a = gate_center + np.array([0.0, gate_half])
        b = gate_center + np.array([0.0, -gate_half])

        segment = b - a
        normal = np.array([segment[1], -segment[0]])
        # The normal has to point the way the UAV is supposed to fly through, otherwise
        #the direction check in crossed_gate never fires.
        if np.dot(normal, gate_center - start) < 0:
            normal = -normal
        gate = (a, b, normal)

        obstacles = [(np.array([width/2, height/2]), self.conf.obs_radius)]
        return start, gate, gate_center, obstacles

    def phi_pot(self):
        return -np.linalg.norm(self.dyn.p - self.gate_center)

    def step(self, action):
        self.p_prev = self.dyn.p.copy()
        p, v = self.dyn.step(action)
        self.t += 1

        gate_crossed = self.geo.crossed_gate(self.p_prev, p)
        if gate_crossed:
            self.next_gate += 1

        collision = self.geo.check_collision(p)
        success = self.next_gate >= self.conf.n_gates
        reward = self.reward(gate_crossed, success, collision)

        termination = success or collision
        t_overshot = self.t >= self.conf.t_max

        info = {}
        if termination or t_overshot:
            info["is_success"] = bool(success)
        return self.get_obs(), reward, termination, t_overshot, info

    def reward(self, gate_crossed, success, collision):
        phi = self.phi_pot()
        r = self.conf.reward.w_prog * (phi - self.phi_prev) - self.conf.reward.w_time
        self.phi_prev = phi
        if gate_crossed:
            r += self.conf.reward.r_gate
        if success:
            r += self.conf.reward.r_finish
        if collision:
            r -= self.conf.reward.r_coll
        return r

    def render(self):
        if self.render_mode is None:
            return
        from .render import draw_frame
        return draw_frame(self)

    def close(self):
        if self.fig is not None:
            import matplotlib.pyplot as plt
            plt.close(self.fig)
            self.fig = None
            self.ax = None
