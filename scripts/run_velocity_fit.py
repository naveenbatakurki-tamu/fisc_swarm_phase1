import sys
from pathlib import Path
import pandas as pd

# Add project root and src/ to import path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.append(str(SRC))

from optimizer import VelocityFitConfig, VelocityFitter

target_df = pd.DataFrame({
    "cell_id": [0, 1, 2],
    "xc": [0.25, 0.75, 1.25],
    "zc": [0.0, 0.0, 0.0],
    "vx_target": [3.2, 4.1, 5.0],
    "p_target": [-0.8, -1.1, -1.5],
})

cfg = VelocityFitConfig(
    m_i=1.0,
    V_j=0.5**3,
    n_min=2,
    n_max=10,
    alpha=1.0,
    tol=1e-6,
    max_iter=200,
    random_seed=42
)

fitter = VelocityFitter(cfg)
fit_df = fitter.fit_dataframe(target_df, v_col="vx_target", p_col="p_target")

print(fit_df[[
    "cell_id", "vx_target", "p_target",
    "N_opt", "v_cmd_mean", "pressure_reconstructed", "loss"
]])

output_dir = Path(__file__).resolve().parents[1] / "data" / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)
fit_df.to_csv(output_dir / "fit_results.csv", index=False)