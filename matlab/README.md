# MATLAB cross-check

MATLAB version of the plant, the PID controllers and the MPC (solved with `quadprog`, so it needs the Optimization Toolbox).

```matlab
cd matlab
run_ev_crosscheck
```

It runs 18 cases (2 cycles x 3 controllers x 3 regenerative shares) and writes the results to `../matlab_results/`. Then compare with the Python results:

```bash
python compare_matlab_python.py
```

Result (MATLAB Online R2026b): all 18 runs matched Python within 0.001 % in net energy and 0.0005 km/h in tracking RMSE.
