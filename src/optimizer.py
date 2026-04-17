# src/optimizer.py
import numpy as np

def fit_cell_velocity(v_target, p_target, cell_volume, cfg):
    best = None
    m = cfg.fitting.agent_mass

    for N in range(cfg.fitting.n_min, cfg.fitting.n_max + 1):
        if N < 2:
            continue

        var_needed = max((3.0 * cell_volume * max(p_target, 1e-6)) / (2.0 * m * N), 0.0)
        sigma = np.sqrt(var_needed)

        offsets = np.linspace(-sigma, sigma, N)
        vx_agents = v_target + offsets
        vz_agents = np.zeros_like(vx_agents)

        mean_v = np.mean(vx_agents)
        p_est = (2.0 * m / (3.0 * cell_volume)) * np.sum((vx_agents - v_target) ** 2)

        vel_loss = (mean_v - v_target) ** 2
        press_loss = (p_est - p_target) ** 2
        loss = cfg.fitting.lambda_vel * vel_loss + cfg.fitting.lambda_press * press_loss

        cand = {
            "N_opt": N,
            "vx_cmd": mean_v,
            "vz_cmd": 0.0,
            "p_est": p_est,
            "loss": loss,
            "vx_agents_template": vx_agents,
            "vz_agents_template": vz_agents,
        }
        if best is None or loss < best["loss"]:
            best = cand

    return best

def fit_all_cells(cells, cfg):
    records = []
    for _, row in cells.iterrows():
        res = fit_cell_velocity(
            v_target=row["vx_target"],
            p_target=row["p_target"],
            cell_volume=row["volume"],
            cfg=cfg
        )
        records.append({**row.to_dict(), **res})
    return records