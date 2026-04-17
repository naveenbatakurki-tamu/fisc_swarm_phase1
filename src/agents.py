# src/agents.py
import numpy as np
from .plant import VelocityPlant2D

class Agent2D:
    def __init__(self, agent_id, x, z, cfg):
        self.agent_id = agent_id
        self.pos = np.array([x, z], dtype=float)
        self.vel = np.zeros(2)
        self.plant = VelocityPlant2D(cfg)
        self.plant.reset(self.vel)
        self.cell_id = None

    def step(self, v_cmd, dt):
        self.vel = self.plant.step(v_cmd, dt)
        self.pos += self.vel * dt

def spawn_seeded_agents(fitted_cells, cfg, rng):
    agents = []
    aid = 0
    for row in fitted_cells:
        n = min(int(row["N_opt"]), cfg.sim.agents_per_cell_cap)
        dx = row["dx"]
        for _ in range(n):
            x = row["xc"] + rng.uniform(-dx/2, dx/2)
            z = row["zc"] + rng.uniform(-dx/2, dx/2)
            agent = Agent2D(aid, x, z, cfg)
            agents.append(agent)
            aid += 1
    return agents