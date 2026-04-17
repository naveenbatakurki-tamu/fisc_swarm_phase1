# scripts/run_phase1_debug.py

from src.metrics import summarize_metrics, centerline_metrics
import pandas as pd


def main():
    target_df = pd.DataFrame({
        "cell_id": [0, 1, 2, 3],
        "xc": [0.0, 1.0, 2.0, 3.0],
        "zc": [0.0, 0.0, 0.0, 0.0],
        "vx_target": [3.0, 5.0, 7.0, 4.0],
        "p_target": [-1.0, -2.0, -3.0, -2.0],
    })

    sim_df = pd.DataFrame({
        "cell_id": [0, 1, 2, 3],
        "u_s": [2.8, 5.1, 6.7, 4.2],
        "rho_s": [4.0, 3.5, 3.0, 3.8],
        "p_s": [-0.9, -2.1, -2.8, -2.2],
    })

    metrics = summarize_metrics(target_df, sim_df)
    print("Global metrics:")
    print(metrics)

    center_df = centerline_metrics(target_df, sim_df)
    print("\nCenterline metrics:")
    print(center_df[[
        "xc",
        "vx_target_norm",
        "u_s_norm",
        "p_target_norm",
        "p_s_norm"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()