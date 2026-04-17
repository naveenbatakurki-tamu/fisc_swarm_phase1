# src/simulation.py
import numpy as np
from .macros import reconstruct_fields

def run_seeded_simulation(agents, mapper, fitted_cells, cfg):
    dt = cfg.sim.dt
    steps = int(cfg.sim.t_final / dt)
    snapshots = []

    for k in range(steps):
        for agent in agents:
            cell_idx, cmd = mapper.command_for_agent(agent.pos, scale_factor=cfg.flow.scale_factor)
            agent.cell_id = cell_idx
            agent.step(cmd, dt)

        if k % 10 == 0:
            fields = reconstruct_fields(agents, fitted_cells)
            fields["time"] = k * dt
            snapshots.append(fields)

    return snapshots