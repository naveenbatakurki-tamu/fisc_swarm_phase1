# src/mapping.py
import numpy as np
from scipy.spatial import cKDTree

class CellMapper2D:
    def __init__(self, fitted_cells):
        self.cells = fitted_cells
        coords = np.array([[r["xc"], r["zc"]] for r in fitted_cells])
        self.tree = cKDTree(coords)

    def query_cell(self, pos):
        _, idx = self.tree.query(pos)
        return idx, self.cells[idx]

    def command_for_agent(self, pos, scale_factor=1.0):
        idx, cell = self.query_cell(pos)
        cmd = np.array([cell["vx_cmd"], cell["vz_cmd"]]) * scale_factor
        return idx, cmd