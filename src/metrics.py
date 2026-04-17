# src/metrics.py
import numpy as np
import pandas as pd


def rmse(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def normalize_velocity(target_df, sim_df):
    vel_ref = max(float(target_df["vx_target"].max()), 1e-9)
    out = pd.DataFrame({
        "cell_id": target_df["cell_id"].values,
        "vx_target_norm": target_df["vx_target"].values / vel_ref,
        "u_s_norm": sim_df["u_s"].values / vel_ref,
    })
    return out, vel_ref


def normalize_pressure(target_df, sim_df):
    p_min = float(target_df["p_target"].min())
    p_ref = max(abs(p_min), 1e-9)

    out = pd.DataFrame({
        "cell_id": target_df["cell_id"].values,
        "p_target_norm": target_df["p_target"].values / p_ref,
        "p_s_norm": sim_df["p_s"].values / p_ref,
    })
    return out, p_ref


def summarize_metrics(target_df, sim_df):
    vel_df, vel_ref = normalize_velocity(target_df, sim_df)
    prs_df, prs_ref = normalize_pressure(target_df, sim_df)

    velocity_rmse = rmse(vel_df["u_s_norm"], vel_df["vx_target_norm"])
    pressure_rmse = rmse(prs_df["p_s_norm"], prs_df["p_target_norm"])
    density_mean = float(sim_df["rho_s"].mean())

    return {
        "velocity_rmse": velocity_rmse,
        "pressure_rmse": pressure_rmse,
        "density_mean": density_mean,
        "velocity_ref": vel_ref,
        "pressure_ref": prs_ref,
    }


def centerline_metrics(target_df, sim_df, z_tol=0.26):
    merged = target_df.merge(
        sim_df[["cell_id", "u_s", "rho_s", "p_s"]],
        on="cell_id",
        how="inner"
    )

    center = merged[np.abs(merged["zc"]) <= z_tol].copy()
    center = center.sort_values("xc")

    vel_ref = max(float(merged["vx_target"].max()), 1e-9)
    p_ref = max(abs(float(merged["p_target"].min())), 1e-9)

    center["vx_target_norm"] = center["vx_target"] / vel_ref
    center["u_s_norm"] = center["u_s"] / vel_ref
    center["p_target_norm"] = center["p_target"] / p_ref
    center["p_s_norm"] = center["p_s"] / p_ref

    return center