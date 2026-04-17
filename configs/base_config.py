from dataclasses import dataclass, field

@dataclass
class GeometryConfig:
    x_min: float = 0.0
    x_max: float = 15.0
    z_min: float = -1.5
    z_max: float = 1.5
    dx: float = 0.5
    throat_x: float = 6.0
    inlet_diameter: float = 3.0
    throat_diameter: float = 1.5
    outlet_diameter: float = 3.0

@dataclass
class FlowConfig:
    inlet_velocity: float = 3.38
    throat_velocity: float = 22.4
    scale_factor: float = 0.10
    pressure_base: float = 1.0
    pressure_drop_gain: float = 0.8

@dataclass
class FittingConfig:
    n_min: int = 2
    n_max: int = 10
    agent_mass: float = 1.0
    lambda_vel: float = 1.0
    lambda_press: float = 1.0
    init_sigma: float = 0.2

@dataclass
class PlantConfig:
    mass: float = 1.0
    rho_air: float = 1.225
    ref_area_x: float = 0.02
    ref_area_z: float = 0.03
    cd_x: float = 1.0
    cd_z: float = 1.2
    thrust_to_weight: float = 2.2
    max_tilt_deg: float = 55.0
    tau_thrust: float = 0.08
    kv: float = 0.5
    g: float = 9.81

@dataclass
class SimConfig:
    dt: float = 0.05
    t_final: float = 20.0
    seed: int = 42
    agents_per_cell_cap: int = 6
    init_mode: str = "seeded"

@dataclass
class Config:
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    flow: FlowConfig = field(default_factory=FlowConfig)
    fitting: FittingConfig = field(default_factory=FittingConfig)
    plant: PlantConfig = field(default_factory=PlantConfig)
    sim: SimConfig = field(default_factory=SimConfig)