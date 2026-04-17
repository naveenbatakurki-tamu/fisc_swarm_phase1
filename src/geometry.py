# src/geometry.py
import numpy as np
import pandas as pd

def nozzle_half_height(x, cfg):
    x0 = cfg.geometry.x_min
    xt = cfg.geometry.throat_x
    x1 = cfg.geometry.x_max
    rin = cfg.geometry.inlet_diameter / 2
    rth = cfg.geometry.throat_diameter / 2
    rout = cfg.geometry.outlet_diameter / 2

    if x <= xt:
        s = (x - x0) / (xt - x0 + 1e-9)
        return rin + (rth - rin) * (3*s**2 - 2*s**3)
    s = (x - xt) / (x1 - xt + 1e-9)
    return rth + (rout - rth) * (3*s**2 - 2*s**3)

def build_control_volume_grid(cfg):
    xs = np.arange(cfg.geometry.x_min, cfg.geometry.x_max, cfg.geometry.dx)
    zs = np.arange(cfg.geometry.z_min, cfg.geometry.z_max, cfg.geometry.dx)

    rows = []
    cid = 0
    for x in xs:
        for z in zs:
            xc = x + cfg.geometry.dx / 2
            zc = z + cfg.geometry.dx / 2
            if abs(zc) <= nozzle_half_height(xc, cfg):
                rows.append({
                    "cell_id": cid,
                    "xc": xc,
                    "zc": zc,
                    "dx": cfg.geometry.dx,
                    "volume": cfg.geometry.dx ** 2,
                    "area_eff": 2.0 * nozzle_half_height(xc, cfg),
                })
                cid += 1
    return pd.DataFrame(rows)