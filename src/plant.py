# src/plant.py
import numpy as np

class VelocityPlant:
    """
    Simplified implementation of the FISC velocity plant.
    Maps commanded body velocities v_cmd to realized velocities u
    with thrust lag, drag, gravity compensation, and saturation. [file:1]
    """

    def __init__(
        self,
        mass: float = 1.0,
        rho_air: float = 1.225,
        S: np.ndarray | None = None,
        Cd: np.ndarray | None = None,
        thrust_to_weight: float = 2.2,
        tilt_max_deg: float = 55.0,
        v_shape: float = 0.5,
        T_lag: float = 0.08,
        dt: float = 0.05,
        feedforward_gain: float = 0.8,
    ):
        # Physical parameters (Section VI.D). [file:1]
        self.m = mass
        self.rho = rho_air
        self.S = np.array(S if S is not None else [0.02 * 0.02, 0.02 * 0.02, 0.02 * 0.03], dtype=float)
        self.Cd = np.array(Cd if Cd is not None else [1.0, 1.0, 1.2], dtype=float)
        self.g = 9.81
        self.Tmax = thrust_to_weight * self.m * self.g
        self.tilt_max = np.deg2rad(tilt_max_deg)
        self.v_shape = v_shape
        self.T_lag = T_lag
        self.dt = dt
        self.k_ff = feedforward_gain

        # State: body velocities (u, v, w) and thrust acceleration a_T. [file:1]
        self.u = np.zeros(3, dtype=float)
        self.a_T = 0.0

    def reset(self, u0=None):
        self.u[:] = 0.0 if u0 is None else np.asarray(u0, dtype=float)
        self.a_T = 0.0

    def _drag_force(self, u_body: np.ndarray) -> np.ndarray:
        # Quadratic drag: F_d = 0.5 * rho * Cd * S * |v| * v, per axis. [file:1]
        v_mag = np.abs(u_body)
        return 0.5 * self.rho * self.Cd * self.S * v_mag * u_body

    def step(self, v_cmd: np.ndarray) -> np.ndarray:
        """
        Advance one time step with commanded body velocity v_cmd (3D vector).
        Returns realized body velocity u (3D). [file:1]
        """
        v_cmd = np.asarray(v_cmd, dtype=float)

        # 1) Velocity error
        e_v = v_cmd - self.u

        # 2) Desired thrust acceleration a_T,d (P-shaping + drag FF + gravity). [file:1]
        a_T_d = self.v_shape * e_v[0]  # use x-axis error as primary shaping

        # Feedforward drag estimate at commanded velocity. [file:1]
        Fd_cmd = self._drag_force(v_cmd)
        a_drag_ff = self.k_ff * (Fd_cmd[0] / self.m)

        # Gravity compensation in z (NED frame, z down). [file:1]
        a_grav = self.g

        a_T_d = a_T_d + a_drag_ff + a_grav

        # 3) First-order lag on thrust acceleration (Eq. 18). [file:1]
        #   da_T/dt = (a_T_d - a_T) / T_lag
        da_T = (a_T_d - self.a_T) / self.T_lag
        self.a_T += da_T * self.dt

        # 4) Compute drag at current velocity. [file:1]
        Fd = self._drag_force(self.u)

        # 5) Translational dynamics (Eq. 17), simplified to x-axis thrust + drag + gravity in z. [file:1]
        #   u_dot = (a_T - Fd_x/m)
        #   w_dot = (a_T - g - Fd_z/m) limited by tilt cone
        u_dot = self.a_T - Fd[0] / self.m
        w_dot = self.a_T - self.g - Fd[2] / self.m

        # Enforce tilt cone: lateral acceleration <= tan(tilt_max) * (a_T). [file:1]
        a_lat_max = np.tan(self.tilt_max) * max(self.a_T, 0.0)
        v_dot = np.clip(-Fd[1] / self.m, -a_lat_max, a_lat_max)

        # Integrate with semi-implicit Euler. [file:1]
        self.u[0] += u_dot * self.dt
        self.u[1] += v_dot * self.dt
        self.u[2] += w_dot * self.dt

        # 6) Thrust saturation (total thrust <= Tmax). [file:1]
        a_total = np.linalg.norm([u_dot, v_dot, w_dot])
        if a_total * self.m > self.Tmax and a_total > 1e-9:
            scale = (self.Tmax / self.m) / a_total
            self.u[:] = self.u * scale

        return self.u.copy()