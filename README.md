# EV Powertrain Simulation and Energy Management

Simulation of a battery-electric car on standard drive cycles, used to compare three speed controllers: PID ("normal driving"), a rule-based eco controller and a model predictive controller (MPC). I also checked how much of the energy saving really comes from the controller and how much from regenerative braking. The main runs were reproduced in MATLAB as a cross-check.

![Controller comparison](outputs/phase3_controller_comparison.png)

## Model

- Longitudinal dynamics: rolling resistance, aerodynamic drag, road grade (1650 kg mid-size EV)
- Motor/inverter efficiency map as a function of speed and torque
- 60 kWh battery as a first-order Thevenin model (R0 + one RC branch); SOC estimated with an EKF (RMSE 0.33 % SOC from a wrong initial guess)
- Blended regenerative + friction braking with power and torque limits
- Drive cycles: EPA UDDS (1369 s, 12.0 km) and WLTC Class 3b (1800 s, 23.3 km), included in `data/`

## Controllers

| Controller | Description | Requested regen share |
|---|---|---:|
| Normal (PID) | follows the speed trace | 45 % |
| Eco | rule-based, limits harsh acceleration | 85 % |
| MPC | 10 s horizon QP solved every second; cost on tracking error, acceleration, jerk and traction energy | 90 % |

## Results

| Cycle | Controller | Net energy (Wh) | Wh/km | Speed RMSE (km/h) |
|---|---|---:|---:|---:|
| UDDS | Normal | 1854 | 154.5 | 3.34 |
| UDDS | Eco | 1609 | 134.0 | 3.75 |
| UDDS | MPC | 1564 | 130.4 | 0.17 |
| WLTC | Normal | 4019 | 172.6 | 2.75 |
| WLTC | Eco | 3663 | 157.3 | 3.06 |
| WLTC | MPC | 3588 | 154.2 | 0.11 |

- MPC reduced speed-tracking error by about 95 % compared with PID
- MPC uses 15.7 % (UDDS) and 10.7 % (WLTC) less energy than normal driving, **but most of that comes from braking**: raising the regenerative share from 45 % to 90 % accounts for 14.9 % and 10.0 %
- With the same regenerative share, MPC saves about 0.9 % compared with eco control, and it was better in all 30 parameter-uncertainty cases (0.81-1.01 %)
- The QP was solved at every step (3171/3171), mean solve time below 1 ms
- In a degraded-battery case (80 % capacity, +60 % resistance, 30 kW regen limit) all controllers stayed stable and MPC still used the least energy

![Energy saving attribution](outputs/energy_saving_attribution.png)

### MATLAB cross-check

`matlab/` re-implements the plant, PID and MPC (with `quadprog`). All 18 runs (2 cycles x 3 controllers x 3 regen shares) matched the Python results within 0.001 % in net energy (run in MATLAB Online R2026b, console log in `matlab_results/`).

## Run it

```bash
pip install -r requirements.txt
python ev_powertrain.py        # about 2 min, results go to outputs/
```

Or open `ev_powertrain.ipynb` in Google Colab. For the MATLAB check: run `matlab/run_ev_crosscheck.m`, copy the results into `matlab_results/` and run `python compare_matlab_python.py`.

## Files

| File | Contents |
|---|---|
| `ev_powertrain.py` / `.ipynb` | model, controllers, studies and plots |
| `data/` | UDDS and WLTC speed traces |
| `matlab/`, `compare_matlab_python.py` | MATLAB re-implementation and comparison |
| `outputs/` | metrics, time series and figures |
| `report/` | short project report (PDF) |

## Limitations

- Parameters are representative values for a mid-size EV, not a specific manufacturer's car
- Temperature effects are simple assumed scenarios
- The MPC uses a simplified energy term inside the optimiser; energy is always evaluated with the full nonlinear model

## Copyright

© Wazeer Ahmed Khan. All rights reserved. See [LICENSE](LICENSE).
