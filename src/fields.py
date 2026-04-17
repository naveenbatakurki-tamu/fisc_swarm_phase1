# src/fields.py
import numpy as np
import pandas as pd
from .geometry import nozzle_half_height

def area_proxy(x, cfg):
    h = nozzle_half_height(x, cfg)
    return max(2.0 * h, 1e-6)

def synthetic_target_fields(cells, cfg):
    xs = cells["xc"].values
    area = np.array([area_proxy(x, cfg) for x in xs])
    area_in = area_proxy(cfg.geometry.x_min + cfg.geometry.dx/2, cfg)

    vx = cfg.flow.inlet_velocity * (area_in / area)
    vx = np.clip(vx, cfg.flow.inlet_velocity, cfg.flow.throat_velocity)
    vz = np.zeros_like(vx)

    vx_scaled = cfg.flow.scale_factor * vx
    pressure = cfg.flow.pressure_base - cfg.flow.pressure_drop_gain * (
        (vx - vx.min()) / (vx.max() - vx.min() + 1e-9)
    )

    out = cells.copy()
    out["vx_target"] = vx_scaled
    out["vz_target"] = vz
    out["p_target"] = pressure
    return out