# src/macros.py
import numpy as np
import pandas as pd

def reconstruct_fields(agents, fitted_cells):
    rows = []
    for idx, cell in enumerate(fitted_cells):
        members = [a for a in agents if a.cell_id == idx]
        if len(members) == 0:
            rows.append({
                "cell_id": cell["cell_id"],
                "xc": cell["xc"],
                "zc": cell["zc"],
                "u_s": 0.0,
                "rho_s": 0.0,
                "p_s": 0.0
            })
            continue

        vx = np.array([a.vel[0] for a in members])
        vz = np.array([a.vel[1] for a in members])

        u_s = np.mean(vx)
        rho_s = len(members) / max(cell["volume"], 1e-6)
        p_s = (2.0 / (3.0 * max(cell["volume"], 1e-6))) * np.sum((vx - u_s) ** 2 + (vz - np.mean(vz)) ** 2)

        rows.append({
            "cell_id": cell["cell_id"],
            "xc": cell["xc"],
            "zc": cell["zc"],
            "u_s": u_s,
            "rho_s": rho_s,
            "p_s": p_s
        })
    return pd.DataFrame(rows)