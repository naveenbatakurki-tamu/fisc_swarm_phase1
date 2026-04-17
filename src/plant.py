# src/plant.py
import numpy as np

class VelocityPlant2D:
    def __init__(self, cfg):
        self.cfg = cfg
        self.v = np.zeros(2)

    def reset(self, v0=None):
        self.v = np.array(v0 if v0 is not None else [0.0, 0.0], dtype=float)

    def step(self, v_cmd, dt):
        v_cmd = np.array(v_cmd, dtype=float)

        max_speed = 7.48
        cmd_norm = np.linalg.norm(v_cmd)
        if cmd_norm > max_speed:
            v_cmd = v_cmd / (cmd_norm + 1e-9) * max_speed

        tau = self.cfg.plant.tau_thrust
        alpha = dt / (tau + dt)
        v_des = (1 - alpha) * self.v + alpha * v_cmd

        drag = np.array([
            0.5 * self.cfg.plant.rho_air * self.cfg.plant.cd_x * self.cfg.plant.ref_area_x * self.v[0] * abs(self.v[0]) / self.cfg.plant.mass,
            0.5 * self.cfg.plant.rho_air * self.cfg.plant.cd_z * self.cfg.plant.ref_area_z * self.v[1] * abs(self.v[1]) / self.cfg.plant.mass,
        ])

        self.v = v_des - dt * drag
        return self.v.copy()