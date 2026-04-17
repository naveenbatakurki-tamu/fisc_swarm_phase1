import numpy as np
import pandas as pd
from dataclasses import dataclass


@dataclass
class VelocityFitConfig:
    m_i: float = 1.0
    V_j: float = 0.5 ** 3
    n_min: int = 2
    n_max: int = 10
    alpha: float = 1.0
    tol: float = 1e-6
    max_iter: int = 100
    random_seed: int = 42


class VelocityFitter:
    def __init__(self, config: VelocityFitConfig):
        self.cfg = config
        self.rng = np.random.default_rng(config.random_seed)

    def _pressure_sigma(self, p_target: float, n_agents: int) -> float:
        val = (2.0 * abs(p_target) * 3.0 * self.cfg.V_j) / max(self.cfg.m_i * n_agents, 1e-12)
        return np.sqrt(max(val, 1e-12))

    def _init_velocities(self, v_target: float, p_target: float, n_agents: int) -> np.ndarray:
        sigma = self._pressure_sigma(p_target, n_agents)
        eps = self.rng.normal(loc=0.0, scale=sigma, size=n_agents)
        eps = eps - np.mean(eps)
        return np.full(n_agents, v_target, dtype=float) + eps

    def _loss(self, v: np.ndarray, v_target: float, p_target: float) -> float:
        mean_term = (v_target - np.mean(v)) ** 2
        pressure_term = (
            p_target - (2.0 * self.cfg.m_i / (3.0 * self.cfg.V_j)) * np.sum((v - v_target) ** 2)
        ) ** 2
        return mean_term + self.cfg.alpha * pressure_term

    def _grad(self, v: np.ndarray, v_target: float, p_target: float) -> np.ndarray:
        n = len(v)
        mean_res = np.mean(v) - v_target
        p_expr = (2.0 * self.cfg.m_i / (3.0 * self.cfg.V_j)) * np.sum((v - v_target) ** 2)
        p_res = p_expr - p_target

        grad_mean = (2.0 / n) * mean_res * np.ones_like(v)
        grad_pressure = (
            2.0
            * self.cfg.alpha
            * p_res
            * (4.0 * self.cfg.m_i / (3.0 * self.cfg.V_j))
            * (v - v_target)
        )
        return grad_mean + grad_pressure

    def _solve_subproblem(self, v_target: float, p_target: float, n_agents: int) -> tuple[np.ndarray, float, int]:
        v = self._init_velocities(v_target, p_target, n_agents)
        lr = 1e-3

        prev_loss = self._loss(v, v_target, p_target)
        for k in range(self.cfg.max_iter):
            g = self._grad(v, v_target, p_target)
            gnorm = np.linalg.norm(g)

            if gnorm < self.cfg.tol:
                break

            trial = v - lr * g
            trial_loss = self._loss(trial, v_target, p_target)

            if trial_loss < prev_loss:
                v = trial
                prev_loss = trial_loss
                lr *= 1.05
            else:
                lr *= 0.5

            if lr < 1e-12:
                break

        return v, prev_loss, k + 1

    def fit_one(self, v_target: float, p_target: float) -> dict:
        best = None

        for n_agents in range(self.cfg.n_min, self.cfg.n_max + 1):
            v_opt, loss, iters = self._solve_subproblem(v_target, p_target, n_agents)
            row = {
                "N_opt": n_agents,
                "loss": float(loss),
                "iters": int(iters),
                "v_cmd_mean": float(np.mean(v_opt)),
                "v_cmd_std": float(np.std(v_opt)),
                "v_cmd_list": v_opt.tolist(),
                "pressure_reconstructed": float(
                    (2.0 * self.cfg.m_i / (3.0 * self.cfg.V_j)) * np.sum((v_opt - v_target) ** 2)
                ),
                "velocity_residual": float(abs(v_target - np.mean(v_opt))),
            }
            if best is None or row["loss"] < best["loss"]:
                best = row

        return best

    def fit_dataframe(
        self,
        df: pd.DataFrame,
        v_col: str = "vx_target",
        p_col: str = "p_target"
    ) -> pd.DataFrame:
        results = []
        for _, row in df.iterrows():
            fit = self.fit_one(float(row[v_col]), float(row[p_col]))
            results.append(fit)

        out = df.reset_index(drop=True).copy()
        fit_df = pd.DataFrame(results)
        return pd.concat([out, fit_df], axis=1)