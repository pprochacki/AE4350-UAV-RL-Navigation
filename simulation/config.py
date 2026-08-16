from dataclasses import dataclass, field


@dataclass
class SensorConfig:
    n_sec: int = 20
    d_max: float = 10.0
    sigma_of: float = 0.0
    squash: str = "tanh"


@dataclass
class RewardConfig:
    w_prog: float = 1.0
    r_gate: float = 5.0
    r_finish: float = 20.0
    r_coll: float = 10.0
    w_time: float = 0.01


@dataclass
class EnvConfig:
    width: float = 20.0
    height: float = 20.0
    dt: float = 0.01
    a_max: float = 2.0
    k_drag: float = 1.0
    t_max: float = 3000
    n_gates: int = 1
    gate_width: float = 3.0
    n_obstacles: int = 1
    obs_radius: float = 1.0
    rand_layout: bool = False
    gamma: float = 0.99
    sensor: SensorConfig = field(default_factory=SensorConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
