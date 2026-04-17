# src/metrics.py
import numpy as np

def rmse(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return np.sqrt(np.mean((a - b) ** 2))

def summarize_metrics(target_df, sim_df):
    merged = target_df.merge(sim_df, on=["cell_id", "xc", "zc"], how="inner")
    return {
        "velocity_rmse": rmse(merged["vx_target"], merged["u_s"]),
        "pressure_rmse": rmse(merged["p_target"], merged["p_s"]),
        "density_mean": merged["rho_s"].mean(),
    }