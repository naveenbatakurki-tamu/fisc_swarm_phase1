# run_phase1_debug.py (sketch)
import numpy as np
import pandas as pd

from src.plant import VelocityPlant
from src.metrics import summarize_metrics, centerline_metrics

DT = 0.05
SIM_T = 20.0  # seconds
S_SCALE = 0.1  # velocity scaling factor used in the paper for swarm vs CFD [file:1]

def assign_cell_id(agent_pos, cells_df):
    # Nearest-center mapping (Eq. 19). [file:1]
    dx = cells_df["xc"].values - agent_pos[0]
    dz = cells_df["zc"].values - agent_pos[2]
    dist2 = dx**2 + dz**2
    idx = np.argmin(dist2)
    return int(cells_df.iloc[idx]["cell_id"])

def run_simulation(cells_df, n_agents=200):
    # Initialize agents uniformly near inlet
    agents_pos = np.zeros((n_agents, 3), dtype=float)
    agents_pos[:, 0] = np.random.uniform(low=0.0, high=0.5, size=n_agents)
    agents_pos[:, 2] = np.random.uniform(low=-0.75, high=0.75, size=n_agents)

    plants = [VelocityPlant(dt=DT) for _ in range(n_agents)]

    records = []

    n_steps = int(SIM_T / DT)
    for k in range(n_steps):
        t = k * DT
        for i in range(n_agents):
            pos = agents_pos[i]

            cell_id = assign_cell_id(pos, cells_df)
            row = cells_df.loc[cells_df["cell_id"] == cell_id].iloc[0]

            v_cmd_body = np.array([S_SCALE * row["vx_cmd"], 0.0, 0.0], dtype=float)  # Eq. 20. [file:1]
            u_real = plants[i].step(v_cmd_body)

            agents_pos[i] += u_real * DT

            records.append(
                {
                    "t": t,
                    "agent": i,
                    "cell_id": cell_id,
                    "x": agents_pos[i, 0],
                    "z": agents_pos[i, 2],
                    "u_x": u_real[0],
                }
            )

    return pd.DataFrame(records)