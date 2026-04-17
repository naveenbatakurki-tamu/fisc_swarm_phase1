# scripts/run_phase1_debug.py
import numpy as np
from configs.base_config import Config
from src.geometry import build_control_volume_grid
from src.fields import synthetic_target_fields
from src.optimizer import fit_all_cells
from src.agents import spawn_seeded_agents
from src.mapping import CellMapper2D
from src.simulation import run_seeded_simulation
from src.metrics import summarize_metrics
from src.plots import scatter_field

def main():
    cfg = Config()
    rng = np.random.default_rng(cfg.sim.seed)

    cells = build_control_volume_grid(cfg)
    target = synthetic_target_fields(cells, cfg)
    fitted = fit_all_cells(target, cfg)

    agents = spawn_seeded_agents(fitted, cfg, rng)
    mapper = CellMapper2D(fitted)
    snapshots = run_seeded_simulation(agents, mapper, fitted, cfg)

    final_fields = snapshots[-1]
    metrics = summarize_metrics(target, final_fields)
    print(metrics)

    scatter_field(target, "vx_target", "Target velocity")
    scatter_field(target, "p_target", "Target pressure")
    scatter_field(final_fields, "u_s", "Simulated swarm velocity")
    scatter_field(final_fields, "p_s", "Simulated swarm pressure")

if __name__ == "__main__":
    main()