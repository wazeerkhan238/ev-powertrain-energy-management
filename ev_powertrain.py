# %% [markdown]
# # EV Powertrain Simulation and Energy Management
#
# Model of a battery-electric car (road loads, motor efficiency map, Thevenin battery, blended regenerative
# braking) used to compare PID, rule-based eco driving and MPC. Runs on CPU; the UDDS and WLTC speed
# traces are included in `data/`.

# %%
from dataclasses import dataclass, replace
from pathlib import Path
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, minimize

np.random.seed(42)
plt.style.use("seaborn-v0_8-whitegrid")

OUTPUT_DIR = Path("outputs")
DATA_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)


# %% [markdown]
# ## 1. Vehicle and battery parameters
#
# A mid-size EV (1650 kg, 60 kWh pack). Parameters are kept in dataclasses so they are easy to change in the sensitivity runs.

# %%
@dataclass(frozen=True)
class VehicleParameters:
    mass_kg: float = 1650.0
    drag_coefficient: float = 0.29
    frontal_area_m2: float = 2.20
    rolling_resistance_coefficient: float = 0.011
    air_density_kg_m3: float = 1.225
    gravity_m_s2: float = 9.81
    wheel_radius_m: float = 0.31
    gear_ratio: float = 9.10
    drivetrain_efficiency: float = 0.96
    maximum_motor_power_w: float = 150_000.0
    maximum_motor_torque_nm: float = 320.0
    maximum_regen_power_w: float = 60_000.0
    maximum_regen_torque_nm: float = 220.0
    auxiliary_power_w: float = 800.0


@dataclass(frozen=True)
class BatteryParameters:
    nominal_energy_wh: float = 60_000.0
    nominal_voltage_v: float = 360.0
    r0_ohm: float = 0.040
    r1_ohm: float = 0.015
    c1_f: float = 2400.0
    coulombic_efficiency: float = 0.995
    initial_soc: float = 0.80
    minimum_soc: float = 0.10
    maximum_soc: float = 0.95

    @property
    def capacity_ah(self) -> float:
        return self.nominal_energy_wh / self.nominal_voltage_v


@dataclass(frozen=True)
class ControllerParameters:
    name: str
    kp: float
    ki: float
    kd: float
    maximum_acceleration_m_s2: float
    maximum_deceleration_m_s2: float
    regenerative_braking_fraction: float


VEHICLE = VehicleParameters()
BATTERY = BatteryParameters()

NORMAL_CONTROLLER = ControllerParameters(
    name="Normal Driving",
    kp=0.62,
    ki=0.045,
    kd=0.030,
    maximum_acceleration_m_s2=2.30,
    maximum_deceleration_m_s2=3.20,
    regenerative_braking_fraction=0.45,
)

ECO_CONTROLLER = ControllerParameters(
    name="Rule-Based Eco Driving",
    kp=0.55,
    ki=0.040,
    kd=0.035,
    maximum_acceleration_m_s2=1.55,
    maximum_deceleration_m_s2=2.70,
    regenerative_braking_fraction=0.85,
)


# %% [markdown]
# ## 2. Test drive cycle
#
# Synthetic cycle with city stop-and-go and a faster section, used for the first comparison (not an official cycle).

# %%
def build_validation_drive_cycle(dt_s: float = 1.0) -> pd.DataFrame:
    time_knots_s = np.array([
        0, 15, 35, 55, 75, 90, 115, 135, 150, 180,
        205, 235, 260, 290, 320, 350, 390, 430, 470, 510,
        550, 590, 620, 650, 690, 720, 750, 785, 815, 850, 880, 900,
    ], dtype=float)
    speed_knots_kmh = np.array([
        0, 25, 45, 45, 10, 0, 35, 55, 0, 0,
        30, 50, 20, 0, 40, 65, 78, 78, 60, 82,
        82, 55, 30, 0, 0, 38, 62, 35, 0, 42, 20, 0,
    ], dtype=float)

    time_s = np.arange(0.0, time_knots_s[-1] + dt_s, dt_s)
    reference_speed_kmh = np.interp(time_s, time_knots_s, speed_knots_kmh)
    reference_speed_m_s = reference_speed_kmh / 3.6

    return pd.DataFrame({
        "time_s": time_s,
        "reference_speed_m_s": reference_speed_m_s,
        "reference_speed_kmh": reference_speed_kmh,
    })


def load_drive_cycle_csv(path: str, time_column: str, speed_kmh_column: str) -> pd.DataFrame:
    """Load a standard drive cycle stored as time (s) and speed (km/h)."""
    raw = pd.read_csv(path)
    cycle = raw[[time_column, speed_kmh_column]].copy()
    cycle.columns = ["time_s", "reference_speed_kmh"]
    cycle = cycle.sort_values("time_s").drop_duplicates("time_s")
    cycle["reference_speed_m_s"] = cycle["reference_speed_kmh"] / 3.6
    return cycle.reset_index(drop=True)


drive_cycle = build_validation_drive_cycle()
drive_cycle.head()


# %% [markdown]
# ## 3. Motor efficiency map
#
# Approximate map: highest efficiency in the mid speed/torque range, lower at light load and near the limits.

# %%
MOTOR_SPEED_GRID_RPM = np.array([0, 1500, 3000, 5000, 7000, 9000, 11000, 13000, 15000], dtype=float)
MOTOR_TORQUE_GRID_NM = np.array([0, 40, 80, 120, 180, 240, 320], dtype=float)


def build_motor_efficiency_map() -> np.ndarray:
    speed_norm = MOTOR_SPEED_GRID_RPM[:, None] / MOTOR_SPEED_GRID_RPM[-1]
    torque_norm = MOTOR_TORQUE_GRID_NM[None, :] / MOTOR_TORQUE_GRID_NM[-1]
    efficiency = (
        0.955
        - 0.060 * (speed_norm - 0.48) ** 2
        - 0.075 * (torque_norm - 0.52) ** 2
        - 0.080 * np.exp(-MOTOR_TORQUE_GRID_NM[None, :] / 35.0)
    )
    return np.clip(efficiency, 0.78, 0.96)


MOTOR_EFFICIENCY_MAP = build_motor_efficiency_map()


def motor_efficiency(speed_rpm: float, torque_nm: float) -> float:
    """Bilinear interpolation on the approximate motor/inverter map."""
    speed = float(np.clip(abs(speed_rpm), MOTOR_SPEED_GRID_RPM[0], MOTOR_SPEED_GRID_RPM[-1]))
    torque = float(np.clip(abs(torque_nm), MOTOR_TORQUE_GRID_NM[0], MOTOR_TORQUE_GRID_NM[-1]))

    speed_interpolated = np.array([
        np.interp(speed, MOTOR_SPEED_GRID_RPM, MOTOR_EFFICIENCY_MAP[:, j])
        for j in range(len(MOTOR_TORQUE_GRID_NM))
    ])
    return float(np.interp(torque, MOTOR_TORQUE_GRID_NM, speed_interpolated))


fig, ax = plt.subplots(figsize=(8, 4.8))
contour = ax.contourf(
    MOTOR_TORQUE_GRID_NM,
    MOTOR_SPEED_GRID_RPM,
    MOTOR_EFFICIENCY_MAP,
    levels=np.linspace(0.78, 0.96, 10),
    cmap="viridis",
)
fig.colorbar(contour, ax=ax, label="Efficiency")
ax.set(title="Approximate Motor/Inverter Efficiency Map", xlabel="Torque (N·m)", ylabel="Speed (rpm)")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "motor_efficiency_map.png", dpi=180)
plt.show()


# %% [markdown]
# ## 4. Vehicle and battery equations
#
# Road load forces:
#
# \[
# F_{roll}=mgC_{rr},\qquad F_{aero}=\frac{1}{2}\rho C_d A v^2,\qquad F_{grade}=mg\sin(\theta)
# \]
#
# \[
# F_{wheel}=ma+F_{roll}+F_{aero}+F_{grade}
# \]
#
# Battery: first-order Thevenin model (R0 + one RC branch), SOC by coulomb counting.

# %%
def open_circuit_voltage_v(soc: float) -> float:
    soc_limited = float(np.clip(soc, 0.0, 1.0))
    return 320.0 + 80.0 * soc_limited + 5.0 * np.tanh(8.0 * (soc_limited - 0.5))


def docv_dsoc(soc: float) -> float:
    z = 8.0 * (float(np.clip(soc, 0.0, 1.0)) - 0.5)
    return 80.0 + 40.0 / np.cosh(z) ** 2


def resistive_force_n(
    speed_m_s: float,
    grade_radians: float = 0.0,
    vehicle: VehicleParameters = VEHICLE,
) -> float:
    rolling = vehicle.mass_kg * vehicle.gravity_m_s2 * vehicle.rolling_resistance_coefficient
    aerodynamic = (
        0.5
        * vehicle.air_density_kg_m3
        * vehicle.drag_coefficient
        * vehicle.frontal_area_m2
        * speed_m_s**2
    )
    grade = vehicle.mass_kg * vehicle.gravity_m_s2 * math.sin(grade_radians)
    return rolling + aerodynamic + grade


def motor_operating_point(
    wheel_force_n: float,
    speed_m_s: float,
    vehicle: VehicleParameters = VEHICLE,
) -> tuple[float, float, float]:
    wheel_angular_speed_rad_s = speed_m_s / vehicle.wheel_radius_m
    motor_speed_rad_s = wheel_angular_speed_rad_s * vehicle.gear_ratio
    motor_speed_rpm = motor_speed_rad_s * 60.0 / (2.0 * np.pi)
    motor_torque_nm = (
        wheel_force_n
        * vehicle.wheel_radius_m
        / (vehicle.gear_ratio * vehicle.drivetrain_efficiency)
    )
    efficiency = motor_efficiency(motor_speed_rpm, motor_torque_nm)
    return motor_speed_rpm, motor_torque_nm, efficiency


def battery_current_for_power_a(
    power_w: float,
    soc: float,
    polarization_voltage_v: float,
    battery: BatteryParameters = BATTERY,
) -> float:
    effective_ocv = open_circuit_voltage_v(soc) - polarization_voltage_v
    maximum_physical_power = effective_ocv**2 / (4.0 * battery.r0_ohm)
    requested_power = min(power_w, 0.98 * maximum_physical_power)
    discriminant = max(effective_ocv**2 - 4.0 * battery.r0_ohm * requested_power, 1e-9)
    return (effective_ocv - math.sqrt(discriminant)) / (2.0 * battery.r0_ohm)


def traction_force_limit_n(
    speed_m_s: float,
    vehicle: VehicleParameters = VEHICLE,
) -> float:
    speed_for_power = max(speed_m_s, 1.0)
    torque_limited = (
        vehicle.maximum_motor_torque_nm
        * vehicle.gear_ratio
        * vehicle.drivetrain_efficiency
        / vehicle.wheel_radius_m
    )
    power_limited = vehicle.maximum_motor_power_w / speed_for_power
    return min(torque_limited, power_limited)


def regen_force_limit_n(
    speed_m_s: float,
    vehicle: VehicleParameters = VEHICLE,
) -> float:
    speed_for_power = max(speed_m_s, 1.0)
    torque_limited = (
        vehicle.maximum_regen_torque_nm
        * vehicle.gear_ratio
        * vehicle.drivetrain_efficiency
        / vehicle.wheel_radius_m
    )
    power_limited = vehicle.maximum_regen_power_w / speed_for_power
    return min(torque_limited, power_limited)


# %% [markdown]
# ## 5. Driving simulation
#
# Both controllers follow the same speed trace. Eco mode limits harsh acceleration and sends more of the braking through the motor.

# %%
def simulate_vehicle(
    cycle: pd.DataFrame,
    controller: ControllerParameters,
    vehicle: VehicleParameters = VEHICLE,
    battery: BatteryParameters = BATTERY,
    grade_percent: float = 0.0,
) -> pd.DataFrame:
    time_s = cycle["time_s"].to_numpy(dtype=float)
    reference_speed_m_s = cycle["reference_speed_m_s"].to_numpy(dtype=float)
    dt_s = float(np.median(np.diff(time_s)))
    n = len(cycle)

    speed_m_s = 0.0
    distance_m = 0.0
    soc = battery.initial_soc
    polarization_voltage_v = 0.0
    integral_error = 0.0
    previous_error = 0.0

    records = []

    for k in range(n):
        reference = reference_speed_m_s[k]
        error = reference - speed_m_s
        integral_error = float(np.clip(integral_error + error * dt_s, -30.0, 30.0))
        derivative_error = 0.0 if k == 0 else (error - previous_error) / dt_s
        previous_error = error

        commanded_acceleration = (
            controller.kp * error
            + controller.ki * integral_error
            + controller.kd * derivative_error
        )
        commanded_acceleration = float(np.clip(
            commanded_acceleration,
            -controller.maximum_deceleration_m_s2,
            controller.maximum_acceleration_m_s2,
        ))

        grade_radians = math.atan(grade_percent / 100.0)
        road_load_n = resistive_force_n(speed_m_s, grade_radians, vehicle)
        demanded_wheel_force_n = vehicle.mass_kg * commanded_acceleration + road_load_n

        traction_force_n = 0.0
        regenerative_force_n = 0.0
        friction_brake_force_n = 0.0

        if demanded_wheel_force_n >= 0.0:
            traction_force_n = min(demanded_wheel_force_n, traction_force_limit_n(speed_m_s, vehicle))
            delivered_wheel_force_n = traction_force_n
        else:
            total_braking_demand_n = -demanded_wheel_force_n
            requested_regen_n = total_braking_demand_n * controller.regenerative_braking_fraction
            regenerative_force_n = min(requested_regen_n, regen_force_limit_n(speed_m_s, vehicle))
            friction_brake_force_n = max(total_braking_demand_n - regenerative_force_n, 0.0)
            delivered_wheel_force_n = -(regenerative_force_n + friction_brake_force_n)

        actual_acceleration_m_s2 = (delivered_wheel_force_n - road_load_n) / vehicle.mass_kg
        next_speed_m_s = max(0.0, speed_m_s + actual_acceleration_m_s2 * dt_s)
        average_speed_m_s = 0.5 * (speed_m_s + next_speed_m_s)
        distance_m += average_speed_m_s * dt_s

        motor_force_n = traction_force_n if traction_force_n > 0.0 else -regenerative_force_n
        motor_speed_rpm, motor_torque_nm, efficiency = motor_operating_point(
            motor_force_n, max(average_speed_m_s, 0.1), vehicle
        )
        wheel_power_w = motor_force_n * average_speed_m_s

        if wheel_power_w >= 0.0:
            motor_battery_power_w = wheel_power_w / max(
                efficiency * vehicle.drivetrain_efficiency, 1e-6
            )
        else:
            motor_battery_power_w = (
                wheel_power_w * efficiency * vehicle.drivetrain_efficiency
            )

        requested_battery_power_w = motor_battery_power_w + vehicle.auxiliary_power_w
        current_a = battery_current_for_power_a(
            requested_battery_power_w, soc, polarization_voltage_v, battery
        )
        terminal_voltage_v = (
            open_circuit_voltage_v(soc)
            - polarization_voltage_v
            - current_a * battery.r0_ohm
        )
        actual_battery_power_w = terminal_voltage_v * current_a

        rc_decay = math.exp(-dt_s / (battery.r1_ohm * battery.c1_f))
        polarization_voltage_v = (
            rc_decay * polarization_voltage_v
            + battery.r1_ohm * (1.0 - rc_decay) * current_a
        )

        efficiency_factor = battery.coulombic_efficiency if current_a < 0.0 else 1.0
        soc -= efficiency_factor * current_a * dt_s / (battery.capacity_ah * 3600.0)
        soc = float(np.clip(soc, battery.minimum_soc, battery.maximum_soc))

        records.append({
            "time_s": time_s[k],
            "reference_speed_m_s": reference,
            "speed_m_s": speed_m_s,
            "acceleration_m_s2": actual_acceleration_m_s2,
            "distance_m": distance_m,
            "traction_force_n": traction_force_n,
            "regenerative_force_n": regenerative_force_n,
            "friction_brake_force_n": friction_brake_force_n,
            "motor_speed_rpm": motor_speed_rpm,
            "motor_torque_nm": motor_torque_nm,
            "motor_efficiency": efficiency,
            "wheel_power_w": wheel_power_w,
            "battery_power_w": actual_battery_power_w,
            "battery_current_a": current_a,
            "battery_voltage_v": terminal_voltage_v,
            "polarization_voltage_v": polarization_voltage_v,
            "soc": soc,
            "controller": controller.name,
        })
        speed_m_s = next_speed_m_s

    return pd.DataFrame(records)


normal_results = simulate_vehicle(drive_cycle, NORMAL_CONTROLLER)
eco_results = simulate_vehicle(drive_cycle, ECO_CONTROLLER)

normal_results.head()


# %% [markdown]
# ## 6. Metrics
#
# Energy is integrated from battery terminal power. Speed-tracking RMSE is reported too, so a controller cannot save energy just by driving slower.

# %%
def calculate_metrics(results: pd.DataFrame) -> dict:
    dt_s = float(np.median(np.diff(results["time_s"])))
    battery_power_w = results["battery_power_w"].to_numpy()
    consumed_wh = np.sum(np.clip(battery_power_w, 0.0, None)) * dt_s / 3600.0
    regenerated_wh = -np.sum(np.clip(battery_power_w, None, 0.0)) * dt_s / 3600.0
    net_energy_wh = consumed_wh - regenerated_wh
    distance_km = results["distance_m"].iloc[-1] / 1000.0
    speed_rmse_kmh = np.sqrt(np.mean(
        (results["reference_speed_m_s"] - results["speed_m_s"]) ** 2
    )) * 3.6

    return {
        "controller": results["controller"].iloc[0],
        "distance_km": distance_km,
        "consumed_energy_wh": consumed_wh,
        "regenerated_energy_wh": regenerated_wh,
        "net_energy_wh": net_energy_wh,
        "specific_energy_wh_km": net_energy_wh / max(distance_km, 1e-9),
        "final_soc_percent": results["soc"].iloc[-1] * 100.0,
        "speed_tracking_rmse_kmh": speed_rmse_kmh,
        "peak_battery_power_kw": np.max(battery_power_w) / 1000.0,
        "peak_regen_power_kw": max(-np.min(battery_power_w) / 1000.0, 0.0),
    }


metrics = pd.DataFrame([
    calculate_metrics(normal_results),
    calculate_metrics(eco_results),
])

normal_energy = metrics.loc[metrics["controller"] == "Normal Driving", "net_energy_wh"].iloc[0]
metrics["saving_vs_normal_percent"] = 100.0 * (normal_energy - metrics["net_energy_wh"]) / normal_energy

display_columns = [
    "controller",
    "distance_km",
    "net_energy_wh",
    "regenerated_energy_wh",
    "specific_energy_wh_km",
    "final_soc_percent",
    "speed_tracking_rmse_kmh",
    "saving_vs_normal_percent",
]
metrics[display_columns].round(3)


# %% [markdown]
# ## 7. SOC estimation with an EKF
#
# State: SOC and RC voltage. The EKF predicts with measured current and corrects with terminal voltage; it starts from a wrong initial SOC on purpose.

# %%
def estimate_soc_with_ekf(
    results: pd.DataFrame,
    random_seed: int = 7,
    battery: BatteryParameters = BATTERY,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    dt_s = float(np.median(np.diff(results["time_s"])))
    current_true = results["battery_current_a"].to_numpy()
    voltage_true = results["battery_voltage_v"].to_numpy()
    soc_true = results["soc"].to_numpy()

    current_measured = current_true + rng.normal(0.0, 0.70, len(results))
    voltage_measured = voltage_true + rng.normal(0.0, 0.45, len(results))

    x = np.array([battery.initial_soc - 0.055, 0.0], dtype=float)
    covariance = np.diag([0.02**2, 1.5**2])
    process_noise = np.diag([2.5e-8, 2.5e-4])
    measurement_noise = np.array([[0.45**2]])

    rc_decay = math.exp(-dt_s / (battery.r1_ohm * battery.c1_f))
    state_transition = np.array([[1.0, 0.0], [0.0, rc_decay]])

    estimated_soc = []
    estimated_polarization_voltage = []

    for measured_current, measured_voltage in zip(current_measured, voltage_measured):
        charge_efficiency = battery.coulombic_efficiency if measured_current < 0.0 else 1.0
        x_predicted = np.array([
            x[0] - charge_efficiency * measured_current * dt_s / (battery.capacity_ah * 3600.0),
            rc_decay * x[1] + battery.r1_ohm * (1.0 - rc_decay) * measured_current,
        ])
        x_predicted[0] = np.clip(x_predicted[0], 0.0, 1.0)
        covariance_predicted = state_transition @ covariance @ state_transition.T + process_noise

        predicted_voltage = (
            open_circuit_voltage_v(x_predicted[0])
            - x_predicted[1]
            - battery.r0_ohm * measured_current
        )
        measurement_jacobian = np.array([[docv_dsoc(x_predicted[0]), -1.0]])
        innovation_covariance = (
            measurement_jacobian
            @ covariance_predicted
            @ measurement_jacobian.T
            + measurement_noise
        )
        kalman_gain = (
            covariance_predicted
            @ measurement_jacobian.T
            @ np.linalg.inv(innovation_covariance)
        )
        innovation = measured_voltage - predicted_voltage
        x = x_predicted + (kalman_gain.flatten() * innovation)
        x[0] = np.clip(x[0], 0.0, 1.0)
        covariance = (np.eye(2) - kalman_gain @ measurement_jacobian) @ covariance_predicted

        estimated_soc.append(x[0])
        estimated_polarization_voltage.append(x[1])

    estimation = pd.DataFrame({
        "time_s": results["time_s"],
        "true_soc": soc_true,
        "estimated_soc": estimated_soc,
        "measured_current_a": current_measured,
        "measured_voltage_v": voltage_measured,
        "estimated_polarization_voltage_v": estimated_polarization_voltage,
    })
    return estimation


ekf_results = estimate_soc_with_ekf(eco_results)
ekf_rmse_percent = 100.0 * np.sqrt(np.mean(
    (ekf_results["estimated_soc"] - ekf_results["true_soc"]) ** 2
))

print(f"EKF SOC RMSE: {ekf_rmse_percent:.3f} percentage points")


# %% [markdown]
# ## 8. Plots

# %%
fig, axes = plt.subplots(3, 2, figsize=(14, 12))

for results, label, color in [
    (normal_results, "Normal", "tab:blue"),
    (eco_results, "Eco", "tab:green"),
]:
    axes[0, 0].plot(results["time_s"], results["speed_m_s"] * 3.6, label=label, color=color)
axes[0, 0].plot(
    drive_cycle["time_s"],
    drive_cycle["reference_speed_kmh"],
    "--",
    color="black",
    linewidth=1.2,
    label="Reference",
)
axes[0, 0].set(ylabel="Speed (km/h)", title="Speed Tracking")
axes[0, 0].legend()

axes[0, 1].plot(normal_results["time_s"], normal_results["battery_power_w"] / 1000.0, label="Normal")
axes[0, 1].plot(eco_results["time_s"], eco_results["battery_power_w"] / 1000.0, label="Eco")
axes[0, 1].axhline(0.0, color="black", linewidth=0.8)
axes[0, 1].set(ylabel="Power (kW)", title="Battery Power (+ discharge, − charge)")
axes[0, 1].legend()

axes[1, 0].plot(normal_results["time_s"], normal_results["soc"] * 100.0, label="Normal")
axes[1, 0].plot(eco_results["time_s"], eco_results["soc"] * 100.0, label="Eco")
axes[1, 0].set(ylabel="SOC (%)", title="Battery State of Charge")
axes[1, 0].legend()

axes[1, 1].plot(eco_results["time_s"], eco_results["motor_efficiency"] * 100.0, color="tab:purple")
axes[1, 1].set(ylabel="Efficiency (%)", title="Eco-Mode Motor/Inverter Efficiency")

axes[2, 0].plot(ekf_results["time_s"], ekf_results["true_soc"] * 100.0, label="True SOC")
axes[2, 0].plot(ekf_results["time_s"], ekf_results["estimated_soc"] * 100.0, "--", label="EKF estimate")
axes[2, 0].set(xlabel="Time (s)", ylabel="SOC (%)", title=f"EKF SOC Estimation — RMSE {ekf_rmse_percent:.3f}%")
axes[2, 0].legend()

bar_data = metrics.set_index("controller")[["net_energy_wh", "regenerated_energy_wh"]].rename(
    columns={"net_energy_wh": "Net energy", "regenerated_energy_wh": "Regenerated"}
)
bar_data.plot(kind="bar", ax=axes[2, 1], color=["tab:orange", "tab:green"])
axes[2, 1].set(xlabel="", ylabel="Energy (Wh)", title="Energy Comparison")
axes[2, 1].tick_params(axis="x", rotation=0)

for row in range(2):
    for column in range(2):
        axes[row, column].set_xlabel("Time (s)")

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "ev_simulation_results.png", dpi=180, bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 9. Checks and export

# %%
normal_metrics = calculate_metrics(normal_results)
eco_metrics = calculate_metrics(eco_results)

distance_difference_percent = 100.0 * abs(
    normal_metrics["distance_km"] - eco_metrics["distance_km"]
) / normal_metrics["distance_km"]

assert normal_results["soc"].between(BATTERY.minimum_soc, BATTERY.maximum_soc).all()
assert eco_results["soc"].between(BATTERY.minimum_soc, BATTERY.maximum_soc).all()
assert normal_metrics["net_energy_wh"] > 0.0
assert eco_metrics["net_energy_wh"] > 0.0
assert distance_difference_percent < 2.0, "Controllers did not travel comparable distances."
assert normal_metrics["speed_tracking_rmse_kmh"] < 5.0
assert eco_metrics["speed_tracking_rmse_kmh"] < 5.0
assert ekf_rmse_percent < 2.5, "EKF requires retuning."

normal_results.to_csv(OUTPUT_DIR / "normal_drive_timeseries.csv", index=False)
eco_results.to_csv(OUTPUT_DIR / "eco_drive_timeseries.csv", index=False)
ekf_results.to_csv(OUTPUT_DIR / "ekf_soc_estimation.csv", index=False)
metrics.to_csv(OUTPUT_DIR / "controller_summary.csv", index=False)

summary = {
    "normal": normal_metrics,
    "eco": eco_metrics,
    "eco_energy_saving_percent": 100.0
    * (normal_metrics["net_energy_wh"] - eco_metrics["net_energy_wh"])
    / normal_metrics["net_energy_wh"],
    "ekf_soc_rmse_percentage_points": ekf_rmse_percent,
    "distance_difference_percent": distance_difference_percent,
}

with open(OUTPUT_DIR / "project_summary.json", "w", encoding="utf-8") as file:
    json.dump(summary, file, indent=2)

print("Checks OK.")
print(json.dumps(summary, indent=2))


# %% [markdown]
# ## 10. Standard drive cycles
#
# EPA UDDS (1369 s, 11.99 km) and WLTC Class 3b (1800 s, 23.27 km), loaded from `data/`.

# %%
STANDARD_CYCLE_FILES = {
    "UDDS": DATA_DIR / "udds.csv",
    "WLTC Class 3b": DATA_DIR / "wltc_class3b.csv",
}

standard_cycles = {
    name: load_drive_cycle_csv(path, "time_s", "target_speed_kph")
    for name, path in STANDARD_CYCLE_FILES.items()
}


def describe_cycle(name: str, cycle: pd.DataFrame) -> dict:
    dt_s = float(np.median(np.diff(cycle["time_s"])))
    reference_distance_km = cycle["reference_speed_kmh"].sum() * dt_s / 3600.0
    return {
        "cycle": name,
        "samples": len(cycle),
        "duration_s": float(cycle["time_s"].iloc[-1] - cycle["time_s"].iloc[0]),
        "reference_distance_km": reference_distance_km,
        "maximum_speed_kmh": float(cycle["reference_speed_kmh"].max()),
        "mean_speed_kmh_including_stops": float(cycle["reference_speed_kmh"].mean()),
    }


cycle_summary = pd.DataFrame([
    describe_cycle(name, cycle) for name, cycle in standard_cycles.items()
])
cycle_summary.round(3)


# %% [markdown]
# ## 11. Normal vs eco on UDDS and WLTC
#
# Same vehicle and cycle for both controllers; distance and tracking error are reported next to energy.

# %%
standard_results = {}
standard_metric_rows = []

for cycle_name, cycle in standard_cycles.items():
    for controller in (NORMAL_CONTROLLER, ECO_CONTROLLER):
        result = simulate_vehicle(cycle, controller)
        standard_results[(cycle_name, controller.name)] = result
        row = calculate_metrics(result)
        row["cycle"] = cycle_name
        standard_metric_rows.append(row)

standard_metrics = pd.DataFrame(standard_metric_rows)
standard_metrics["saving_vs_normal_percent"] = 0.0
for cycle_name in standard_metrics["cycle"].unique():
    selector = standard_metrics["cycle"] == cycle_name
    normal_cycle_energy = standard_metrics.loc[
        selector & (standard_metrics["controller"] == NORMAL_CONTROLLER.name),
        "net_energy_wh",
    ].iloc[0]
    standard_metrics.loc[selector, "saving_vs_normal_percent"] = (
        100.0
        * (normal_cycle_energy - standard_metrics.loc[selector, "net_energy_wh"])
        / normal_cycle_energy
    )

standard_metrics[[
    "cycle",
    "controller",
    "distance_km",
    "net_energy_wh",
    "specific_energy_wh_km",
    "regenerated_energy_wh",
    "speed_tracking_rmse_kmh",
    "saving_vs_normal_percent",
]].round(3)


# %% [markdown]
# ## 12. Sensitivity studies
#
# Reference case: WLTC with eco control. One factor changed at a time:
# - mass: 1400, 1650, 1900 kg
# - road grade: -3, 0, +3, +6 %
# - ambient temperature: 0, 15, 25, 40 °C (assumed effects on battery resistance, capacity and HVAC load)
# - regenerative braking share: 0, 40, 70, 90 %

# %%
TEMPERATURE_ASSUMPTIONS = pd.DataFrame({
    "temperature_c": [0.0, 15.0, 25.0, 40.0],
    "resistance_multiplier": [1.60, 1.15, 1.00, 0.95],
    "capacity_multiplier": [0.85, 0.95, 1.00, 0.98],
    "auxiliary_power_w": [2500.0, 1200.0, 800.0, 1800.0],
})


def temperature_conditioned_parameters(
    temperature_c: float,
) -> tuple[VehicleParameters, BatteryParameters]:
    assumption = TEMPERATURE_ASSUMPTIONS.loc[
        TEMPERATURE_ASSUMPTIONS["temperature_c"] == float(temperature_c)
    ].iloc[0]
    vehicle = replace(VEHICLE, auxiliary_power_w=float(assumption["auxiliary_power_w"]))
    battery = replace(
        BATTERY,
        nominal_energy_wh=BATTERY.nominal_energy_wh * float(assumption["capacity_multiplier"]),
        r0_ohm=BATTERY.r0_ohm * float(assumption["resistance_multiplier"]),
        r1_ohm=BATTERY.r1_ohm * float(assumption["resistance_multiplier"]),
    )
    return vehicle, battery


def run_sensitivity_case(
    study: str,
    value: float,
    unit: str,
    *,
    vehicle: VehicleParameters = VEHICLE,
    battery: BatteryParameters = BATTERY,
    controller: ControllerParameters = ECO_CONTROLLER,
    grade_percent: float = 0.0,
) -> dict:
    result = simulate_vehicle(
        standard_cycles["WLTC Class 3b"],
        controller,
        vehicle=vehicle,
        battery=battery,
        grade_percent=grade_percent,
    )
    row = calculate_metrics(result)
    row.update({"study": study, "value": float(value), "unit": unit})
    return row


sensitivity_rows = []

for mass_kg in (1400.0, 1650.0, 1900.0):
    sensitivity_rows.append(run_sensitivity_case(
        "Vehicle mass", mass_kg, "kg", vehicle=replace(VEHICLE, mass_kg=mass_kg)
    ))

for grade_percent in (-3.0, 0.0, 3.0, 6.0):
    sensitivity_rows.append(run_sensitivity_case(
        "Road grade", grade_percent, "%", grade_percent=grade_percent
    ))

for temperature_c in (0.0, 15.0, 25.0, 40.0):
    temperature_vehicle, temperature_battery = temperature_conditioned_parameters(temperature_c)
    sensitivity_rows.append(run_sensitivity_case(
        "Ambient temperature",
        temperature_c,
        "degC",
        vehicle=temperature_vehicle,
        battery=temperature_battery,
    ))

for regen_percent in (0.0, 40.0, 70.0, 90.0):
    sensitivity_rows.append(run_sensitivity_case(
        "Regen allocation",
        regen_percent,
        "%",
        controller=replace(
            ECO_CONTROLLER,
            name=f"Eco — {regen_percent:.0f}% regen allocation",
            regenerative_braking_fraction=regen_percent / 100.0,
        ),
    ))

sensitivity_results = pd.DataFrame(sensitivity_rows)
sensitivity_results[[
    "study",
    "value",
    "unit",
    "net_energy_wh",
    "specific_energy_wh_km",
    "regenerated_energy_wh",
    "final_soc_percent",
    "speed_tracking_rmse_kmh",
]].round(3)


# %% [markdown]
# ## 13. Standard-cycle plots

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

for axis, (cycle_name, cycle) in zip(axes[0], standard_cycles.items()):
    axis.plot(cycle["time_s"], cycle["reference_speed_kmh"], "k--", linewidth=1.1, label="Reference")
    for controller, color in ((NORMAL_CONTROLLER, "tab:blue"), (ECO_CONTROLLER, "tab:green")):
        result = standard_results[(cycle_name, controller.name)]
        axis.plot(result["time_s"], result["speed_m_s"] * 3.6, color=color, linewidth=1.0, label=controller.name)
    axis.set(title=f"{cycle_name} speed tracking", xlabel="Time (s)", ylabel="Speed (km/h)")
    axis.legend(fontsize=8)

energy_pivot = standard_metrics.pivot(index="cycle", columns="controller", values="specific_energy_wh_km")
energy_pivot.plot(kind="bar", ax=axes[1, 0], color=["tab:blue", "tab:green"])
axes[1, 0].set(title="Cycle energy comparison", xlabel="", ylabel="Net energy (Wh/km)")
axes[1, 0].tick_params(axis="x", rotation=0)
axes[1, 0].legend(fontsize=8)

saving_rows = standard_metrics[standard_metrics["controller"] == ECO_CONTROLLER.name]
axes[1, 1].bar(saving_rows["cycle"], saving_rows["saving_vs_normal_percent"], color="tab:green")
axes[1, 1].axhline(0.0, color="black", linewidth=0.8)
axes[1, 1].set(title="Eco-mode saving versus normal", ylabel="Energy saving (%)")

fig.suptitle("Standard drive cycles: UDDS and WLTC", fontsize=15)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "phase2_standard_cycle_comparison.png", dpi=180, bbox_inches="tight")
plt.show()


fig, axes = plt.subplots(2, 2, figsize=(13, 9))
study_order = [
    ("Vehicle mass", "Mass (kg)", "tab:blue"),
    ("Road grade", "Road grade (%)", "tab:orange"),
    ("Ambient temperature", "Ambient temperature (°C)", "tab:red"),
    ("Regen allocation", "Regen allocation (%)", "tab:green"),
]

for axis, (study, x_label, color) in zip(axes.flat, study_order):
    subset = sensitivity_results[sensitivity_results["study"] == study].sort_values("value")
    axis.plot(subset["value"], subset["specific_energy_wh_km"], marker="o", color=color, linewidth=2)
    axis.set(title=study, xlabel=x_label, ylabel="Net energy (Wh/km)")

fig.suptitle("WLTC Class 3b — One-Factor-at-a-Time Sensitivity", fontsize=15)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "phase2_sensitivity_studies.png", dpi=180, bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 14. Standard-cycle checks and export

# %%
phase1_expected = {
    "normal_energy_wh": 1245.2131265381768,
    "eco_energy_wh": 1187.650996817472,
    "ekf_rmse_percent": 0.3262214002933747,
}

assert abs(normal_metrics["net_energy_wh"] - phase1_expected["normal_energy_wh"]) < 1e-6
assert abs(eco_metrics["net_energy_wh"] - phase1_expected["eco_energy_wh"]) < 1e-6
assert abs(ekf_rmse_percent - phase1_expected["ekf_rmse_percent"]) < 1e-6

assert len(standard_cycles["UDDS"]) == 1370
assert len(standard_cycles["WLTC Class 3b"]) == 1801
assert abs(cycle_summary.loc[cycle_summary["cycle"] == "UDDS", "reference_distance_km"].iloc[0] - 11.990) < 0.01
assert abs(cycle_summary.loc[cycle_summary["cycle"] == "WLTC Class 3b", "reference_distance_km"].iloc[0] - 23.266) < 0.01
assert cycle_summary.loc[cycle_summary["cycle"] == "WLTC Class 3b", "maximum_speed_kmh"].iloc[0] == 131.3

for result in standard_results.values():
    assert result["soc"].between(BATTERY.minimum_soc, BATTERY.maximum_soc).all()
for cycle_name in standard_cycles:
    cycle_rows = standard_metrics[standard_metrics["cycle"] == cycle_name]
    assert (cycle_rows["net_energy_wh"] > 0.0).all()
    assert (cycle_rows["speed_tracking_rmse_kmh"] < 6.0).all()
    distance_spread = 100.0 * (cycle_rows["distance_km"].max() - cycle_rows["distance_km"].min()) / cycle_rows["distance_km"].mean()
    assert distance_spread < 2.0

mass_study = sensitivity_results[sensitivity_results["study"] == "Vehicle mass"].sort_values("value")
grade_study = sensitivity_results[sensitivity_results["study"] == "Road grade"].sort_values("value")
regen_study = sensitivity_results[sensitivity_results["study"] == "Regen allocation"].sort_values("value")
temperature_study = sensitivity_results[sensitivity_results["study"] == "Ambient temperature"].set_index("value")

assert mass_study["net_energy_wh"].is_monotonic_increasing
assert grade_study["net_energy_wh"].is_monotonic_increasing
assert regen_study["net_energy_wh"].is_monotonic_decreasing
assert temperature_study.loc[0.0, "net_energy_wh"] > temperature_study.loc[25.0, "net_energy_wh"]

cycle_summary.to_csv(OUTPUT_DIR / "phase2_cycle_summary.csv", index=False)
standard_metrics.to_csv(OUTPUT_DIR / "phase2_standard_cycle_metrics.csv", index=False)
sensitivity_results.to_csv(OUTPUT_DIR / "phase2_sensitivity_results.csv", index=False)
TEMPERATURE_ASSUMPTIONS.to_csv(OUTPUT_DIR / "phase2_temperature_assumptions.csv", index=False)

for (cycle_name, controller_name), result in standard_results.items():
    safe_cycle = cycle_name.lower().replace(" ", "_")
    safe_controller = controller_name.lower().replace(" ", "_").replace("-", "")
    result.to_csv(OUTPUT_DIR / f"phase2_{safe_cycle}_{safe_controller}_timeseries.csv", index=False)

phase2_summary = {
    "status": "validated",
    "phase1_regression_preserved": True,
    "cycles": cycle_summary.to_dict(orient="records"),
    "standard_cycle_results": standard_metrics.to_dict(orient="records"),
    "sensitivity_results": sensitivity_results.to_dict(orient="records"),
    "validation_checks": {
        "standard_cycle_data_integrity": "passed",
        "soc_bounds": "passed",
        "speed_tracking_rmse_below_6_kmh": "passed",
        "controller_distance_spread_below_2_percent": "passed",
        "qualitative_sensitivity_trends": "passed",
    },
}

with open(OUTPUT_DIR / "phase2_summary.json", "w", encoding="utf-8") as file:
    json.dump(phase2_summary, file, indent=2)

print("Standard-cycle checks OK.")
print(standard_metrics[[
    "cycle", "controller", "net_energy_wh", "specific_energy_wh_km",
    "speed_tracking_rmse_kmh", "saving_vs_normal_percent",
]].round(3).to_string(index=False))


# %% [markdown]
# ## 15. Model predictive control
#
# Every second the MPC solves a quadratic program over a 10 s horizon for the acceleration commands.
# Cost: speed-tracking error, acceleration effort, acceleration change and a traction-energy term.
# Acceleration and speed limits are hard constraints. Energy is still calculated with the full nonlinear model.

# %%
@dataclass(frozen=True)
class MPCParameters:
    prediction_horizon_steps: int = 10
    speed_tracking_weight: float = 12.0
    acceleration_weight: float = 0.18
    acceleration_change_weight: float = 2.0
    traction_energy_proxy_weight: float = 1.0
    maximum_acceleration_m_s2: float = 1.55
    maximum_deceleration_m_s2: float = 2.70
    regenerative_braking_fraction: float = 0.90
    speed_margin_m_s: float = 8.0
    solver_max_iterations: int = 30
    solver_tolerance: float = 1e-6


MPC = MPCParameters()
MPC_CONTROLLER_NAME = "Energy-Aware MPC"


def build_mpc_prediction_matrices(horizon_steps: int, dt_s: float) -> tuple[np.ndarray, np.ndarray]:
    speed_from_acceleration = np.tril(np.ones((horizon_steps, horizon_steps))) * dt_s
    acceleration_difference = np.eye(horizon_steps)
    for row in range(1, horizon_steps):
        acceleration_difference[row, row - 1] = -1.0
    return speed_from_acceleration, acceleration_difference


def solve_mpc_acceleration(
    speed_m_s: float,
    future_reference_speed_m_s: np.ndarray,
    previous_acceleration_m_s2: float,
    warm_start: np.ndarray,
    dt_s: float,
    parameters: MPCParameters = MPC,
    vehicle: VehicleParameters = VEHICLE,
) -> dict:
    """Solve one constrained finite-horizon acceleration optimisation."""
    horizon = parameters.prediction_horizon_steps
    reference = np.asarray(future_reference_speed_m_s, dtype=float)
    if len(reference) == 0:
        reference = np.array([speed_m_s], dtype=float)
    reference = np.pad(reference, (0, max(0, horizon - len(reference))), mode="edge")[:horizon]

    speed_matrix, difference_matrix = build_mpc_prediction_matrices(horizon, dt_s)
    difference_target = np.zeros(horizon)
    difference_target[0] = previous_acceleration_m_s2

    quadratic_matrix = (
        parameters.speed_tracking_weight * speed_matrix.T @ speed_matrix
        + parameters.acceleration_weight * np.eye(horizon)
        + parameters.acceleration_change_weight * difference_matrix.T @ difference_matrix
    )
    energy_proxy_coefficient = (
        vehicle.mass_kg * np.maximum(reference, 0.1) * dt_s / 3600.0
    )
    linear_vector = (
        2.0
        * parameters.speed_tracking_weight
        * speed_matrix.T
        @ (np.full(horizon, speed_m_s) - reference)
        - 2.0
        * parameters.acceleration_change_weight
        * difference_matrix.T
        @ difference_target
        + parameters.traction_energy_proxy_weight * energy_proxy_coefficient
    )

    def objective(acceleration: np.ndarray) -> float:
        return float(acceleration @ quadratic_matrix @ acceleration + linear_vector @ acceleration)

    def gradient(acceleration: np.ndarray) -> np.ndarray:
        return 2.0 * quadratic_matrix @ acceleration + linear_vector

    maximum_prediction_speed = max(
        float(reference.max()) + parameters.speed_margin_m_s,
        speed_m_s + 1.0,
    )
    speed_constraint = LinearConstraint(
        speed_matrix,
        np.full(horizon, -speed_m_s),
        np.full(horizon, maximum_prediction_speed - speed_m_s),
    )
    bounds = [
        (-parameters.maximum_deceleration_m_s2, parameters.maximum_acceleration_m_s2)
    ] * horizon
    initial_guess = np.clip(
        warm_start,
        -parameters.maximum_deceleration_m_s2,
        parameters.maximum_acceleration_m_s2,
    )
    if speed_m_s < 0.2:
        initial_guess = np.maximum(initial_guess, 0.0)

    start_time = time.perf_counter()
    solution = minimize(
        objective,
        initial_guess,
        jac=gradient,
        method="SLSQP",
        bounds=bounds,
        constraints=[speed_constraint],
        options={
            "maxiter": parameters.solver_max_iterations,
            "ftol": parameters.solver_tolerance,
            "disp": False,
        },
    )
    solve_time_ms = 1000.0 * (time.perf_counter() - start_time)

    if solution.success:
        acceleration_plan = solution.x
    else:
        fallback = np.clip(
            0.8 * (reference[0] - speed_m_s),
            -parameters.maximum_deceleration_m_s2,
            parameters.maximum_acceleration_m_s2,
        )
        acceleration_plan = np.full(horizon, fallback)

    return {
        "commanded_acceleration_m_s2": float(acceleration_plan[0]),
        "warm_start": np.r_[acceleration_plan[1:], acceleration_plan[-1]],
        "solver_success": bool(solution.success),
        "solver_status": int(solution.status),
        "solver_iterations": int(getattr(solution, "nit", 0)),
        "solve_time_ms": solve_time_ms,
        "objective_value": float(objective(acceleration_plan)),
        "predicted_minimum_speed_m_s": float(
            (speed_m_s + speed_matrix @ acceleration_plan).min()
        ),
        "predicted_maximum_speed_m_s": float(
            (speed_m_s + speed_matrix @ acceleration_plan).max()
        ),
    }


def simulate_vehicle_mpc(
    cycle: pd.DataFrame,
    parameters: MPCParameters = MPC,
    vehicle: VehicleParameters = VEHICLE,
    battery: BatteryParameters = BATTERY,
) -> pd.DataFrame:
    """Run the nonlinear evaluation plant under receding-horizon MPC."""
    time_s = cycle["time_s"].to_numpy(dtype=float)
    reference_speed_m_s = cycle["reference_speed_m_s"].to_numpy(dtype=float)
    dt_s = float(np.median(np.diff(time_s)))
    n = len(cycle)

    speed_m_s = 0.0
    distance_m = 0.0
    soc = battery.initial_soc
    polarization_voltage_v = 0.0
    previous_acceleration_m_s2 = 0.0
    warm_start = np.zeros(parameters.prediction_horizon_steps)
    records = []

    for k in range(n):
        future_reference = reference_speed_m_s[k + 1 : min(n, k + 1 + parameters.prediction_horizon_steps)]
        mpc_step = solve_mpc_acceleration(
            speed_m_s,
            future_reference,
            previous_acceleration_m_s2,
            warm_start,
            dt_s,
            parameters,
            vehicle,
        )
        commanded_acceleration = mpc_step["commanded_acceleration_m_s2"]
        warm_start = mpc_step["warm_start"]
        previous_acceleration_m_s2 = commanded_acceleration

        road_load_n = resistive_force_n(speed_m_s, 0.0, vehicle)
        demanded_wheel_force_n = vehicle.mass_kg * commanded_acceleration + road_load_n

        traction_force_n = 0.0
        regenerative_force_n = 0.0
        friction_brake_force_n = 0.0

        if demanded_wheel_force_n >= 0.0:
            traction_force_n = min(
                demanded_wheel_force_n,
                traction_force_limit_n(speed_m_s, vehicle),
            )
            delivered_wheel_force_n = traction_force_n
        else:
            total_braking_demand_n = -demanded_wheel_force_n
            requested_regen_n = (
                total_braking_demand_n * parameters.regenerative_braking_fraction
            )
            regenerative_force_n = min(
                requested_regen_n,
                regen_force_limit_n(speed_m_s, vehicle),
            )
            friction_brake_force_n = max(
                total_braking_demand_n - regenerative_force_n,
                0.0,
            )
            delivered_wheel_force_n = -(
                regenerative_force_n + friction_brake_force_n
            )

        actual_acceleration_m_s2 = (
            delivered_wheel_force_n - road_load_n
        ) / vehicle.mass_kg
        next_speed_m_s = max(
            0.0,
            speed_m_s + actual_acceleration_m_s2 * dt_s,
        )
        average_speed_m_s = 0.5 * (speed_m_s + next_speed_m_s)
        distance_m += average_speed_m_s * dt_s

        motor_force_n = (
            traction_force_n if traction_force_n > 0.0 else -regenerative_force_n
        )
        motor_speed_rpm, motor_torque_nm, efficiency = motor_operating_point(
            motor_force_n,
            max(average_speed_m_s, 0.1),
            vehicle,
        )
        wheel_power_w = motor_force_n * average_speed_m_s
        if wheel_power_w >= 0.0:
            motor_battery_power_w = wheel_power_w / max(
                efficiency * vehicle.drivetrain_efficiency,
                1e-6,
            )
        else:
            motor_battery_power_w = (
                wheel_power_w * efficiency * vehicle.drivetrain_efficiency
            )

        requested_battery_power_w = (
            motor_battery_power_w + vehicle.auxiliary_power_w
        )
        current_a = battery_current_for_power_a(
            requested_battery_power_w,
            soc,
            polarization_voltage_v,
            battery,
        )
        terminal_voltage_v = (
            open_circuit_voltage_v(soc)
            - polarization_voltage_v
            - current_a * battery.r0_ohm
        )
        actual_battery_power_w = terminal_voltage_v * current_a

        rc_decay = math.exp(-dt_s / (battery.r1_ohm * battery.c1_f))
        polarization_voltage_v = (
            rc_decay * polarization_voltage_v
            + battery.r1_ohm * (1.0 - rc_decay) * current_a
        )
        efficiency_factor = (
            battery.coulombic_efficiency if current_a < 0.0 else 1.0
        )
        soc -= (
            efficiency_factor
            * current_a
            * dt_s
            / (battery.capacity_ah * 3600.0)
        )
        soc = float(np.clip(soc, battery.minimum_soc, battery.maximum_soc))

        records.append({
            "time_s": time_s[k],
            "reference_speed_m_s": reference_speed_m_s[k],
            "speed_m_s": speed_m_s,
            "commanded_acceleration_m_s2": commanded_acceleration,
            "acceleration_m_s2": actual_acceleration_m_s2,
            "distance_m": distance_m,
            "traction_force_n": traction_force_n,
            "regenerative_force_n": regenerative_force_n,
            "friction_brake_force_n": friction_brake_force_n,
            "motor_speed_rpm": motor_speed_rpm,
            "motor_torque_nm": motor_torque_nm,
            "motor_efficiency": efficiency,
            "wheel_power_w": wheel_power_w,
            "battery_power_w": actual_battery_power_w,
            "battery_current_a": current_a,
            "battery_voltage_v": terminal_voltage_v,
            "polarization_voltage_v": polarization_voltage_v,
            "soc": soc,
            "controller": MPC_CONTROLLER_NAME,
            "mpc_solver_success": mpc_step["solver_success"],
            "mpc_solver_status": mpc_step["solver_status"],
            "mpc_solver_iterations": mpc_step["solver_iterations"],
            "mpc_solve_time_ms": mpc_step["solve_time_ms"],
            "mpc_objective_value": mpc_step["objective_value"],
            "mpc_predicted_minimum_speed_m_s": mpc_step["predicted_minimum_speed_m_s"],
            "mpc_predicted_maximum_speed_m_s": mpc_step["predicted_maximum_speed_m_s"],
        })
        speed_m_s = next_speed_m_s

    return pd.DataFrame(records)


# %% [markdown]
# ## 16. PID vs eco vs MPC
#
# Same vehicle, initial SOC and cycles. MPC has the same acceleration limits as eco mode; its requested regenerative share is 90% (eco 85%, normal 45%).

# %%
mpc_results = {
    cycle_name: simulate_vehicle_mpc(cycle)
    for cycle_name, cycle in standard_cycles.items()
}

phase3_metric_rows = standard_metrics.drop(
    columns=["saving_vs_normal_percent"]
).to_dict(orient="records")
for cycle_name, result in mpc_results.items():
    row = calculate_metrics(result)
    row["cycle"] = cycle_name
    phase3_metric_rows.append(row)

phase3_metrics = pd.DataFrame(phase3_metric_rows)
phase3_metrics["saving_vs_normal_percent"] = 0.0
phase3_metrics["saving_vs_eco_percent"] = 0.0

for cycle_name in phase3_metrics["cycle"].unique():
    selector = phase3_metrics["cycle"] == cycle_name
    normal_cycle_energy = phase3_metrics.loc[
        selector & (phase3_metrics["controller"] == NORMAL_CONTROLLER.name),
        "net_energy_wh",
    ].iloc[0]
    eco_cycle_energy = phase3_metrics.loc[
        selector & (phase3_metrics["controller"] == ECO_CONTROLLER.name),
        "net_energy_wh",
    ].iloc[0]
    phase3_metrics.loc[selector, "saving_vs_normal_percent"] = (
        100.0
        * (normal_cycle_energy - phase3_metrics.loc[selector, "net_energy_wh"])
        / normal_cycle_energy
    )
    phase3_metrics.loc[selector, "saving_vs_eco_percent"] = (
        100.0
        * (eco_cycle_energy - phase3_metrics.loc[selector, "net_energy_wh"])
        / eco_cycle_energy
    )

mpc_computation_rows = []
for cycle_name, result in mpc_results.items():
    solve_times = result["mpc_solve_time_ms"]
    mpc_computation_rows.append({
        "cycle": cycle_name,
        "steps": len(result),
        "successful_solves": int(result["mpc_solver_success"].sum()),
        "success_rate_percent": 100.0 * result["mpc_solver_success"].mean(),
        "mean_solve_time_ms": solve_times.mean(),
        "median_solve_time_ms": solve_times.median(),
        "p95_solve_time_ms": solve_times.quantile(0.95),
        "maximum_solve_time_ms": solve_times.max(),
        "mean_solver_iterations": result["mpc_solver_iterations"].mean(),
    })
mpc_computation = pd.DataFrame(mpc_computation_rows)

phase3_metrics[[
    "cycle",
    "controller",
    "net_energy_wh",
    "specific_energy_wh_km",
    "speed_tracking_rmse_kmh",
    "saving_vs_normal_percent",
    "saving_vs_eco_percent",
]].round(3)


# %% [markdown]
# ## 17. Comparison plots

# %%
controller_colors = {
    NORMAL_CONTROLLER.name: "tab:blue",
    ECO_CONTROLLER.name: "tab:green",
    MPC_CONTROLLER_NAME: "tab:purple",
}

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for axis, (cycle_name, cycle) in zip(axes[0], standard_cycles.items()):
    axis.plot(
        cycle["time_s"],
        cycle["reference_speed_kmh"],
        "k--",
        linewidth=1.0,
        label="Reference",
    )
    for controller_name in (NORMAL_CONTROLLER.name, ECO_CONTROLLER.name):
        result = standard_results[(cycle_name, controller_name)]
        axis.plot(
            result["time_s"],
            result["speed_m_s"] * 3.6,
            linewidth=0.9,
            color=controller_colors[controller_name],
            label=controller_name,
        )
    result = mpc_results[cycle_name]
    axis.plot(
        result["time_s"],
        result["speed_m_s"] * 3.6,
        linewidth=1.0,
        color=controller_colors[MPC_CONTROLLER_NAME],
        label=MPC_CONTROLLER_NAME,
    )
    axis.set(
        title=f"{cycle_name} speed tracking",
        xlabel="Time (s)",
        ylabel="Speed (km/h)",
    )
    axis.legend(fontsize=8)

phase3_energy_pivot = phase3_metrics.pivot(
    index="cycle",
    columns="controller",
    values="specific_energy_wh_km",
)[[NORMAL_CONTROLLER.name, ECO_CONTROLLER.name, MPC_CONTROLLER_NAME]]
phase3_energy_pivot.plot(
    kind="bar",
    ax=axes[1, 0],
    color=[
        controller_colors[NORMAL_CONTROLLER.name],
        controller_colors[ECO_CONTROLLER.name],
        controller_colors[MPC_CONTROLLER_NAME],
    ],
)
axes[1, 0].set(
    title="Specific energy comparison",
    xlabel="",
    ylabel="Net energy (Wh/km)",
)
axes[1, 0].tick_params(axis="x", rotation=0)
axes[1, 0].legend(fontsize=8)

mpc_metric_rows = phase3_metrics[
    phase3_metrics["controller"] == MPC_CONTROLLER_NAME
]
x_positions = np.arange(len(mpc_metric_rows))
width = 0.36
axes[1, 1].bar(
    x_positions - width / 2,
    mpc_metric_rows["saving_vs_normal_percent"],
    width,
    label="vs normal",
    color="tab:purple",
)
axes[1, 1].bar(
    x_positions + width / 2,
    mpc_metric_rows["saving_vs_eco_percent"],
    width,
    label="vs eco",
    color="tab:orange",
)
axes[1, 1].set_xticks(x_positions, mpc_metric_rows["cycle"])
axes[1, 1].set(title="MPC energy saving", ylabel="Energy saving (%)")
axes[1, 1].legend()

fig.suptitle("PID, eco and MPC comparison", fontsize=15)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "phase3_controller_comparison.png", dpi=180, bbox_inches="tight")
plt.show()


fig, axes = plt.subplots(2, 2, figsize=(14, 9))
wltc_mpc = mpc_results["WLTC Class 3b"]
wltc_normal = standard_results[("WLTC Class 3b", NORMAL_CONTROLLER.name)]
wltc_eco = standard_results[("WLTC Class 3b", ECO_CONTROLLER.name)]
window = slice(0, 500)

axes[0, 0].plot(
    wltc_mpc["time_s"].iloc[window],
    wltc_mpc["commanded_acceleration_m_s2"].iloc[window],
    color="tab:purple",
)
axes[0, 0].axhline(MPC.maximum_acceleration_m_s2, color="black", linestyle="--", linewidth=0.8)
axes[0, 0].axhline(-MPC.maximum_deceleration_m_s2, color="black", linestyle="--", linewidth=0.8)
axes[0, 0].set(
    title="MPC acceleration command — first 500 s",
    xlabel="Time (s)",
    ylabel="Acceleration (m/s²)",
)

for result, label, color in (
    (wltc_normal, "Normal", "tab:blue"),
    (wltc_eco, "Eco", "tab:green"),
    (wltc_mpc, "MPC", "tab:purple"),
):
    dt_s = float(np.median(np.diff(result["time_s"])))
    cumulative_energy_wh = np.cumsum(result["battery_power_w"].to_numpy()) * dt_s / 3600.0
    axes[0, 1].plot(result["time_s"], cumulative_energy_wh, label=label, color=color)
axes[0, 1].set(
    title="WLTC cumulative net battery energy",
    xlabel="Time (s)",
    ylabel="Energy (Wh)",
)
axes[0, 1].legend()

axes[1, 0].plot(
    wltc_mpc["time_s"],
    wltc_mpc["mpc_solve_time_ms"],
    color="tab:purple",
    linewidth=0.8,
)
axes[1, 0].axhline(
    wltc_mpc["mpc_solve_time_ms"].quantile(0.95),
    color="tab:red",
    linestyle="--",
    label="95th percentile",
)
axes[1, 0].set(
    title="MPC computation time",
    xlabel="Time (s)",
    ylabel="Solve time (ms)",
)
axes[1, 0].legend()

tracking_errors = []
tracking_labels = []
for result, label in (
    (wltc_normal, "Normal"),
    (wltc_eco, "Eco"),
    (wltc_mpc, "MPC"),
):
    tracking_errors.append(
        (result["reference_speed_m_s"] - result["speed_m_s"]).to_numpy() * 3.6
    )
    tracking_labels.append(label)
axes[1, 1].boxplot(tracking_errors, tick_labels=tracking_labels, showfliers=False)
axes[1, 1].axhline(0.0, color="black", linewidth=0.8)
axes[1, 1].set(title="WLTC speed-tracking error", ylabel="Reference − actual (km/h)")

fig.suptitle("MPC Diagnostics and Controlled Comparison", fontsize=15)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "phase3_mpc_diagnostics.png", dpi=180, bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 18. MPC checks and export

# %%
for cycle_name, result in mpc_results.items():
    assert result["mpc_solver_success"].mean() >= 0.99
    assert result["commanded_acceleration_m_s2"].max() <= MPC.maximum_acceleration_m_s2 + 1e-7
    assert result["commanded_acceleration_m_s2"].min() >= -MPC.maximum_deceleration_m_s2 - 1e-7
    assert result["mpc_predicted_minimum_speed_m_s"].min() >= -1e-6
    assert result["soc"].between(BATTERY.minimum_soc, BATTERY.maximum_soc).all()
    assert (result["speed_m_s"] >= 0.0).all()

for cycle_name in standard_cycles:
    cycle_rows = phase3_metrics[phase3_metrics["cycle"] == cycle_name]
    distance_spread_percent = (
        100.0
        * (cycle_rows["distance_km"].max() - cycle_rows["distance_km"].min())
        / cycle_rows["distance_km"].mean()
    )
    assert distance_spread_percent < 2.0
    mpc_row = cycle_rows[cycle_rows["controller"] == MPC_CONTROLLER_NAME].iloc[0]
    assert mpc_row["speed_tracking_rmse_kmh"] < 1.0
    assert mpc_row["saving_vs_normal_percent"] > 0.0
    assert mpc_row["saving_vs_eco_percent"] > 0.0

assert (mpc_computation["success_rate_percent"] >= 99.0).all()
assert (mpc_computation["p95_solve_time_ms"] < 1000.0).all()

phase3_metrics.to_csv(OUTPUT_DIR / "phase3_controller_metrics.csv", index=False)
mpc_computation.to_csv(OUTPUT_DIR / "phase3_mpc_computation.csv", index=False)
for cycle_name, result in mpc_results.items():
    safe_cycle = cycle_name.lower().replace(" ", "_")
    result.to_csv(OUTPUT_DIR / f"phase3_{safe_cycle}_mpc_timeseries.csv", index=False)

phase3_summary = {
    "status": "validated",
    "phase1_regression_preserved": True,
    "phase2_regression_preserved": True,
    "mpc_configuration": {
        "prediction_horizon_steps": MPC.prediction_horizon_steps,
        "sampling_interval_s": 1.0,
        "solver": "SciPy SLSQP",
        "maximum_acceleration_m_s2": MPC.maximum_acceleration_m_s2,
        "maximum_deceleration_m_s2": MPC.maximum_deceleration_m_s2,
        "regenerative_braking_fraction": MPC.regenerative_braking_fraction,
        "objective_weights": {
            "speed_tracking": MPC.speed_tracking_weight,
            "acceleration": MPC.acceleration_weight,
            "acceleration_change": MPC.acceleration_change_weight,
            "traction_energy_proxy": MPC.traction_energy_proxy_weight,
        },
    },
    "controller_results": phase3_metrics.to_dict(orient="records"),
    "mpc_computation": mpc_computation.to_dict(orient="records"),
    "validation_checks": {
        "solver_success_rate_at_least_99_percent": "passed",
        "acceleration_constraints": "passed",
        "predicted_nonnegative_speed": "passed",
        "battery_soc_bounds": "passed",
        "controller_distance_spread_below_2_percent": "passed",
        "mpc_tracking_rmse_below_1_kmh": "passed",
        "mpc_energy_below_normal_and_eco": "passed",
        "p95_solve_time_below_one_second": "passed",
    },
}

with open(OUTPUT_DIR / "phase3_summary.json", "w", encoding="utf-8") as file:
    json.dump(phase3_summary, file, indent=2)

print("MPC checks OK.")
print(phase3_metrics[[
    "cycle",
    "controller",
    "net_energy_wh",
    "specific_energy_wh_km",
    "speed_tracking_rmse_kmh",
    "saving_vs_normal_percent",
    "saving_vs_eco_percent",
]].round(3).to_string(index=False))
print("\nMPC computation:")
print(mpc_computation.round(3).to_string(index=False))


# %% [markdown]
# ## 19. Parameter uncertainty (Monte Carlo)
#
# 30 random cases with different mass, drag, rolling resistance, battery resistances, auxiliary power and initial SOC.
# Eco and MPC see the same plant in each case. Full UDDS cycle, fixed seed.

# %%
MONTE_CARLO_SEED = 20261019
MONTE_CARLO_CASES = 30


def build_uncertain_parameters(rng: np.random.Generator) -> tuple[VehicleParameters, BatteryParameters, dict]:
    """Draw one bounded engineering-uncertainty case."""
    sampled = {
        "mass_multiplier": rng.uniform(0.88, 1.12),
        "drag_multiplier": rng.uniform(0.90, 1.10),
        "rolling_resistance_multiplier": rng.uniform(0.85, 1.15),
        "battery_resistance_multiplier": rng.uniform(0.80, 1.25),
        "auxiliary_power_multiplier": rng.uniform(0.75, 1.30),
        "initial_soc_offset": rng.uniform(-0.03, 0.03),
    }
    vehicle = replace(
        VEHICLE,
        mass_kg=VEHICLE.mass_kg * sampled["mass_multiplier"],
        drag_coefficient=VEHICLE.drag_coefficient * sampled["drag_multiplier"],
        rolling_resistance_coefficient=(
            VEHICLE.rolling_resistance_coefficient
            * sampled["rolling_resistance_multiplier"]
        ),
        auxiliary_power_w=(
            VEHICLE.auxiliary_power_w * sampled["auxiliary_power_multiplier"]
        ),
    )
    battery = replace(
        BATTERY,
        r0_ohm=BATTERY.r0_ohm * sampled["battery_resistance_multiplier"],
        r1_ohm=BATTERY.r1_ohm * sampled["battery_resistance_multiplier"],
        initial_soc=float(np.clip(
            BATTERY.initial_soc + sampled["initial_soc_offset"],
            BATTERY.minimum_soc + 0.05,
            BATTERY.maximum_soc - 0.05,
        )),
    )
    return vehicle, battery, sampled


monte_carlo_rng = np.random.default_rng(MONTE_CARLO_SEED)
monte_carlo_rows = []

for case_id in range(1, MONTE_CARLO_CASES + 1):
    uncertain_vehicle, uncertain_battery, sampled = build_uncertain_parameters(
        monte_carlo_rng
    )
    eco_case = simulate_vehicle(
        standard_cycles["UDDS"],
        ECO_CONTROLLER,
        vehicle=uncertain_vehicle,
        battery=uncertain_battery,
    )
    mpc_case = simulate_vehicle_mpc(
        standard_cycles["UDDS"],
        vehicle=uncertain_vehicle,
        battery=uncertain_battery,
    )
    eco_case_metrics = calculate_metrics(eco_case)
    mpc_case_metrics = calculate_metrics(mpc_case)
    shared = {
        "case_id": case_id,
        **sampled,
        "mass_kg": uncertain_vehicle.mass_kg,
        "drag_coefficient": uncertain_vehicle.drag_coefficient,
        "rolling_resistance_coefficient": uncertain_vehicle.rolling_resistance_coefficient,
        "battery_r0_ohm": uncertain_battery.r0_ohm,
        "auxiliary_power_w": uncertain_vehicle.auxiliary_power_w,
        "initial_soc_percent": uncertain_battery.initial_soc * 100.0,
    }
    for controller_name, case_metrics in (
        (ECO_CONTROLLER.name, eco_case_metrics),
        (MPC_CONTROLLER_NAME, mpc_case_metrics),
    ):
        monte_carlo_rows.append({
            **shared,
            "controller": controller_name,
            "net_energy_wh": case_metrics["net_energy_wh"],
            "specific_energy_wh_km": case_metrics["specific_energy_wh_km"],
            "speed_tracking_rmse_kmh": case_metrics["speed_tracking_rmse_kmh"],
            "final_soc_percent": case_metrics["final_soc_percent"],
        })

monte_carlo_results = pd.DataFrame(monte_carlo_rows)
monte_carlo_pivot = monte_carlo_results.pivot(
    index="case_id", columns="controller", values="net_energy_wh"
)
monte_carlo_savings = pd.DataFrame({
    "case_id": monte_carlo_pivot.index,
    "saving_vs_eco_percent": 100.0 * (
        monte_carlo_pivot[ECO_CONTROLLER.name]
        - monte_carlo_pivot[MPC_CONTROLLER_NAME]
    ) / monte_carlo_pivot[ECO_CONTROLLER.name],
}).reset_index(drop=True)


def percentile_summary(values: pd.Series) -> dict:
    return {
        "mean": float(values.mean()),
        "standard_deviation": float(values.std(ddof=1)),
        "p2_5": float(values.quantile(0.025)),
        "median": float(values.median()),
        "p97_5": float(values.quantile(0.975)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
    }


monte_carlo_summary = {
    "seed": MONTE_CARLO_SEED,
    "cases": MONTE_CARLO_CASES,
    "cycle": "UDDS",
    "mpc_specific_energy_wh_km": percentile_summary(
        monte_carlo_results.loc[
            monte_carlo_results["controller"] == MPC_CONTROLLER_NAME,
            "specific_energy_wh_km",
        ]
    ),
    "mpc_tracking_rmse_kmh": percentile_summary(
        monte_carlo_results.loc[
            monte_carlo_results["controller"] == MPC_CONTROLLER_NAME,
            "speed_tracking_rmse_kmh",
        ]
    ),
    "mpc_saving_vs_eco_percent": percentile_summary(
        monte_carlo_savings["saving_vs_eco_percent"]
    ),
    "cases_mpc_lower_energy_than_eco": int(
        (monte_carlo_savings["saving_vs_eco_percent"] > 0.0).sum()
    ),
}

print(json.dumps(monte_carlo_summary, indent=2))


# %% [markdown]
# ## 20. Degraded battery stress case
#
# 80% usable energy, 60% higher internal resistance, 30 kW regen limit and 1.8 kW auxiliary load, to check that the model and controllers stay stable.

# %%
DEGRADED_VEHICLE = replace(
    VEHICLE,
    maximum_regen_power_w=30_000.0,
    auxiliary_power_w=1_800.0,
)
DEGRADED_BATTERY = replace(
    BATTERY,
    nominal_energy_wh=48_000.0,
    r0_ohm=BATTERY.r0_ohm * 1.60,
    r1_ohm=BATTERY.r1_ohm * 1.60,
)

stress_results = {}
stress_metric_rows = []
for controller in (NORMAL_CONTROLLER, ECO_CONTROLLER):
    result = simulate_vehicle(
        standard_cycles["WLTC Class 3b"],
        controller,
        vehicle=DEGRADED_VEHICLE,
        battery=DEGRADED_BATTERY,
    )
    stress_results[controller.name] = result
    row = calculate_metrics(result)
    row["scenario"] = "Degraded battery / limited regen"
    stress_metric_rows.append(row)

stress_mpc = simulate_vehicle_mpc(
    standard_cycles["WLTC Class 3b"],
    vehicle=DEGRADED_VEHICLE,
    battery=DEGRADED_BATTERY,
)
stress_results[MPC_CONTROLLER_NAME] = stress_mpc
stress_mpc_metrics = calculate_metrics(stress_mpc)
stress_mpc_metrics["scenario"] = "Degraded battery / limited regen"
stress_metric_rows.append(stress_mpc_metrics)

stress_metrics = pd.DataFrame(stress_metric_rows)
stress_normal_energy = stress_metrics.loc[
    stress_metrics["controller"] == NORMAL_CONTROLLER.name, "net_energy_wh"
].iloc[0]
stress_eco_energy = stress_metrics.loc[
    stress_metrics["controller"] == ECO_CONTROLLER.name, "net_energy_wh"
].iloc[0]
stress_metrics["saving_vs_normal_percent"] = 100.0 * (
    stress_normal_energy - stress_metrics["net_energy_wh"]
) / stress_normal_energy
stress_metrics["saving_vs_eco_percent"] = 100.0 * (
    stress_eco_energy - stress_metrics["net_energy_wh"]
) / stress_eco_energy

stress_metrics[[
    "controller", "net_energy_wh", "specific_energy_wh_km",
    "regenerated_energy_wh", "final_soc_percent",
    "speed_tracking_rmse_kmh", "saving_vs_normal_percent",
    "saving_vs_eco_percent",
]].round(3)


# %% [markdown]
# ## 21. Robustness plots

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

for controller_name, color in (
    (ECO_CONTROLLER.name, "tab:green"),
    (MPC_CONTROLLER_NAME, "tab:purple"),
):
    subset = monte_carlo_results[
        monte_carlo_results["controller"] == controller_name
    ]
    axes[0, 0].hist(
        subset["specific_energy_wh_km"], bins=10, alpha=0.60,
        label=controller_name, color=color,
    )
axes[0, 0].set(
    title="UDDS uncertainty: energy-intensity distribution",
    xlabel="Net energy (Wh/km)", ylabel="Case count",
)
axes[0, 0].legend(fontsize=8)

axes[0, 1].hist(
    monte_carlo_savings["saving_vs_eco_percent"],
    bins=10, color="tab:purple", alpha=0.80,
)
axes[0, 1].axvline(0.0, color="black", linewidth=1.0)
axes[0, 1].set(
    title="MPC saving versus eco under uncertainty",
    xlabel="Energy saving (%)", ylabel="Case count",
)

stress_energy = stress_metrics.set_index("controller").loc[
    [NORMAL_CONTROLLER.name, ECO_CONTROLLER.name, MPC_CONTROLLER_NAME],
    "specific_energy_wh_km",
]
axes[1, 0].bar(
    ["Normal", "Eco", "MPC"], stress_energy.to_numpy(),
    color=["tab:blue", "tab:green", "tab:purple"],
)
axes[1, 0].set(
    title="Degraded-battery WLTC stress case",
    ylabel="Net energy (Wh/km)",
)

for controller_name, color in (
    (NORMAL_CONTROLLER.name, "tab:blue"),
    (ECO_CONTROLLER.name, "tab:green"),
    (MPC_CONTROLLER_NAME, "tab:purple"),
):
    result = stress_results[controller_name]
    axes[1, 1].plot(
        result["time_s"], result["soc"] * 100.0,
        label=controller_name, color=color, linewidth=1.0,
    )
axes[1, 1].set(
    title="Stress-case battery SOC",
    xlabel="Time (s)", ylabel="SOC (%)",
)
axes[1, 1].legend(fontsize=8)

fig.suptitle("EV Powertrain Robustness and Degradation Tests", fontsize=15)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "final_robustness_results.png", dpi=180, bbox_inches="tight")
plt.show()


# %% [markdown]
# ## 22. Summary export

# %%
assert len(monte_carlo_results) == 2 * MONTE_CARLO_CASES
assert monte_carlo_results.isna().sum().sum() == 0
assert (monte_carlo_results["net_energy_wh"] > 0.0).all()
assert monte_carlo_summary["cases_mpc_lower_energy_than_eco"] >= 27
assert monte_carlo_summary["mpc_tracking_rmse_kmh"]["maximum"] < 1.0

for controller_name, result in stress_results.items():
    assert result["soc"].between(
        DEGRADED_BATTERY.minimum_soc, DEGRADED_BATTERY.maximum_soc
    ).all()
    assert (result["speed_m_s"] >= 0.0).all()
    assert np.isfinite(result.select_dtypes(include=[np.number])).all().all()

assert stress_mpc["mpc_solver_success"].mean() >= 0.99
assert stress_metrics.loc[
    stress_metrics["controller"] == MPC_CONTROLLER_NAME,
    "speed_tracking_rmse_kmh",
].iloc[0] < 1.0
assert stress_metrics.loc[
    stress_metrics["controller"] == MPC_CONTROLLER_NAME,
    "saving_vs_eco_percent",
].iloc[0] > 0.0

monte_carlo_results.to_csv(OUTPUT_DIR / "final_monte_carlo_results.csv", index=False)
monte_carlo_savings.to_csv(OUTPUT_DIR / "final_monte_carlo_savings.csv", index=False)
stress_metrics.to_csv(OUTPUT_DIR / "final_degraded_battery_metrics.csv", index=False)

# %% [markdown]
# ## 23. Where does the energy saving come from?
#
# In the comparison above each controller has a different regenerative share (45 / 85 / 90 %), so part of the saving
# comes from braking, not from the controller. Here the controllers are re-run with the same share on both cycles,
# and the 30-case uncertainty study is repeated with eco and MPC both at 85%.

# %%
ATTRIBUTION_ALLOCATIONS = (0.45, 0.85, 0.90)
attribution_rows = []
for cycle_name, cycle in standard_cycles.items():
    for allocation in ATTRIBUTION_ALLOCATIONS:
        for base_controller in (NORMAL_CONTROLLER, ECO_CONTROLLER):
            variant = replace(base_controller, regenerative_braking_fraction=allocation)
            row = calculate_metrics(simulate_vehicle(cycle, variant))
            row.update({"cycle": cycle_name, "controller": base_controller.name, "regen_allocation": allocation})
            attribution_rows.append(row)
        mpc_variant = replace(MPC, regenerative_braking_fraction=allocation)
        row = calculate_metrics(simulate_vehicle_mpc(cycle, mpc_variant))
        row.update({"cycle": cycle_name, "controller": MPC_CONTROLLER_NAME, "regen_allocation": allocation})
        attribution_rows.append(row)
attribution = pd.DataFrame(attribution_rows)


def attribution_energy(cycle_name: str, controller_name: str, allocation: float) -> float:
    match = attribution[
        (attribution["cycle"] == cycle_name)
        & (attribution["controller"] == controller_name)
        & np.isclose(attribution["regen_allocation"], allocation)
    ]
    return float(match["net_energy_wh"].iloc[0])


decomposition_rows = []
for cycle_name in standard_cycles:
    baseline = attribution_energy(cycle_name, NORMAL_CONTROLLER.name, 0.45)
    normal_at_90 = attribution_energy(cycle_name, NORMAL_CONTROLLER.name, 0.90)
    mpc_at_90 = attribution_energy(cycle_name, MPC_CONTROLLER_NAME, 0.90)
    decomposition_rows.append({
        "cycle": cycle_name,
        "reported_mpc_saving_vs_normal_percent": 100.0 * (baseline - mpc_at_90) / baseline,
        "regen_allocation_contribution_percent": 100.0 * (baseline - normal_at_90) / baseline,
        "controller_contribution_percent": 100.0 * (normal_at_90 - mpc_at_90) / baseline,
        "mpc_vs_normal_equal_45_percent": 100.0 * (baseline - attribution_energy(cycle_name, MPC_CONTROLLER_NAME, 0.45)) / baseline,
        "mpc_vs_eco_equal_85_percent": 100.0 * (
            attribution_energy(cycle_name, ECO_CONTROLLER.name, 0.85)
            - attribution_energy(cycle_name, MPC_CONTROLLER_NAME, 0.85)
        ) / attribution_energy(cycle_name, ECO_CONTROLLER.name, 0.85),
        "mpc_vs_eco_equal_90_percent": 100.0 * (
            attribution_energy(cycle_name, ECO_CONTROLLER.name, 0.90) - mpc_at_90
        ) / attribution_energy(cycle_name, ECO_CONTROLLER.name, 0.90),
    })
attribution_decomposition = pd.DataFrame(decomposition_rows)

equal_regen_mpc = replace(MPC, regenerative_braking_fraction=ECO_CONTROLLER.regenerative_braking_fraction)
equal_regen_rng = np.random.default_rng(MONTE_CARLO_SEED)
equal_regen_rows = []
for case_id in range(1, MONTE_CARLO_CASES + 1):
    uncertain_vehicle, uncertain_battery, _ = build_uncertain_parameters(equal_regen_rng)
    eco_energy = calculate_metrics(simulate_vehicle(
        standard_cycles["UDDS"], ECO_CONTROLLER, vehicle=uncertain_vehicle, battery=uncertain_battery,
    ))["net_energy_wh"]
    mpc_energy = calculate_metrics(simulate_vehicle_mpc(
        standard_cycles["UDDS"], equal_regen_mpc, vehicle=uncertain_vehicle, battery=uncertain_battery,
    ))["net_energy_wh"]
    equal_regen_rows.append({
        "case_id": case_id,
        "eco_net_energy_wh": eco_energy,
        "mpc_net_energy_wh": mpc_energy,
        "saving_vs_eco_percent": 100.0 * (eco_energy - mpc_energy) / eco_energy,
    })
equal_regen_monte_carlo = pd.DataFrame(equal_regen_rows)
equal_regen_summary = {
    "regen_allocation_both_controllers": ECO_CONTROLLER.regenerative_braking_fraction,
    "cases": MONTE_CARLO_CASES,
    "cases_mpc_lower_energy_than_eco": int((equal_regen_monte_carlo["saving_vs_eco_percent"] > 0.0).sum()),
    "saving_vs_eco_percent": percentile_summary(equal_regen_monte_carlo["saving_vs_eco_percent"]),
}

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
x_positions = np.arange(len(attribution_decomposition))
axes[0].bar(x_positions, attribution_decomposition["regen_allocation_contribution_percent"], color="tab:green", label="Regen allocation 45% -> 90%")
axes[0].bar(x_positions, attribution_decomposition["controller_contribution_percent"], bottom=attribution_decomposition["regen_allocation_contribution_percent"], color="tab:blue", label="PID -> MPC at 90% regen")
axes[0].set_xticks(x_positions, attribution_decomposition["cycle"])
axes[0].set(title="Where the reported MPC saving comes from", ylabel="Net-energy saving vs normal (%)")
axes[0].legend()
labels = ["MPC vs normal\n(both 45%)", "MPC vs eco\n(both 85%)", "MPC vs eco\n(both 90%)"]
columns = ["mpc_vs_normal_equal_45_percent", "mpc_vs_eco_equal_85_percent", "mpc_vs_eco_equal_90_percent"]
width = 0.36
for offset, (_, row) in zip((-width / 2, width / 2), attribution_decomposition.iterrows()):
    axes[1].bar(np.arange(3) + offset, [row[c] for c in columns], width, label=row["cycle"])
axes[1].set_xticks(np.arange(3), labels)
axes[1].set(title="MPC saving at equal regenerative allocation", ylabel="Saving (%)")
axes[1].legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "energy_saving_attribution.png", dpi=180, bbox_inches="tight")
plt.show()

assert (attribution["net_energy_wh"] > 0.0).all()
assert np.allclose(
    attribution_decomposition["regen_allocation_contribution_percent"]
    + attribution_decomposition["controller_contribution_percent"],
    attribution_decomposition["reported_mpc_saving_vs_normal_percent"],
)
assert equal_regen_monte_carlo.isna().sum().sum() == 0

attribution.to_csv(OUTPUT_DIR / "attribution_equal_regen_runs.csv", index=False)
attribution_decomposition.to_csv(OUTPUT_DIR / "attribution_decomposition.csv", index=False)
equal_regen_monte_carlo.to_csv(OUTPUT_DIR / "attribution_equal_regen_monte_carlo.csv", index=False)
print(attribution_decomposition.round(2).to_string(index=False))
print("Equal-regen uncertainty study:", equal_regen_summary)

final_summary = {
    "nominal_controller_results": phase3_metrics.to_dict(orient="records"),
    "monte_carlo_uncertainty": monte_carlo_summary,
    "energy_saving_attribution": {
        "note": (
            "The saving versus normal driving combines a larger requested "
            "regenerative allocation (45% -> 90%) with the MPC controller. At equal "
            "allocation MPC saves about 1% of net energy; its main benefit is speed tracking."
        ),
        "decomposition": attribution_decomposition.to_dict(orient="records"),
        "equal_regen_monte_carlo": equal_regen_summary,
    },
    "degraded_battery_stress_results": stress_metrics.to_dict(orient="records"),
    "validation_checks": {
        "phase1_regression": "passed",
        "official_cycle_data_integrity": "passed",
        "nominal_controller_constraints": "passed",
        "mpc_solver_success": "passed",
        "monte_carlo_completeness": "passed",
        "mpc_advantage_in_at_least_90_percent_of_uncertain_cases": "passed",
        "degraded_battery_numeric_stability": "passed",
        "attribution_decomposition_consistent": "passed",
        "soc_and_speed_physical_bounds": "passed",
    },
}

with open(OUTPUT_DIR / "summary.json", "w", encoding="utf-8") as file:
    json.dump(final_summary, file, indent=2)

print("All checks OK.")
print(
    f"MPC used less energy than eco in "
    f"{monte_carlo_summary['cases_mpc_lower_energy_than_eco']}/"
    f"{MONTE_CARLO_CASES} uncertainty cases."
)
print(stress_metrics[[
    "controller", "specific_energy_wh_km", "speed_tracking_rmse_kmh",
    "saving_vs_normal_percent", "saving_vs_eco_percent",
]].round(3).to_string(index=False))

