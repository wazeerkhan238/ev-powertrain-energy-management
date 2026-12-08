"""Compare the MATLAB cross-check (matlab_results/) with the Python results (outputs/).

Usage, after running matlab/run_ev_crosscheck.m in MATLAB Online:
    python compare_matlab_python.py

Writes matlab_results/matlab_python_comparison.csv, a figure and a verdict JSON.
PID runs use identical arithmetic, so they should agree to about 0.01%.
MPC differs slightly because MATLAB solves each QP exactly (quadprog) while
Python uses SLSQP limited to 30 iterations; agreement within 1% energy and
0.05 km/h tracking RMSE is the pass criterion.
"""

from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
MATLAB = ROOT / "matlab_results"
PY = ROOT / "outputs"

matlab = pd.read_csv(MATLAB / "matlab_controller_metrics.csv")
python = pd.read_csv(PY / "attribution_equal_regen_runs.csv")
keys = ["cycle", "controller", "regen_allocation"]
for frame in (matlab, python):
    frame["regen_allocation"] = frame["regen_allocation"].round(2)
metrics = ["net_energy_wh", "consumed_energy_wh", "regenerated_energy_wh", "distance_km",
           "final_soc_percent", "speed_tracking_rmse_kmh"]
merged = python[keys + metrics].merge(matlab[keys + metrics], on=keys, suffixes=("_python", "_matlab"))
if merged.empty:
    raise SystemExit("No matching rows: check that run_ev_crosscheck.m finished.")
for metric in metrics:
    merged[f"{metric}_diff_percent"] = 100.0 * (
        merged[f"{metric}_matlab"] - merged[f"{metric}_python"]
    ) / merged[f"{metric}_python"].abs().clip(lower=1e-9)
merged["rmse_abs_diff_kmh"] = (merged["speed_tracking_rmse_kmh_matlab"] - merged["speed_tracking_rmse_kmh_python"]).abs()

is_mpc = merged["controller"] == "Energy-Aware MPC"
energy_tol = np.where(is_mpc, 1.0, 0.05)
rmse_tol = np.where(is_mpc, 0.05, 0.005)
merged["pass"] = (merged["net_energy_wh_diff_percent"].abs() <= energy_tol) & (merged["rmse_abs_diff_kmh"] <= rmse_tol)
merged.to_csv(MATLAB / "matlab_python_comparison.csv", index=False)

# Attribution re-derived from MATLAB numbers
def energy(frame, cycle, controller, alloc, suffix):
    row = frame[(frame.cycle == cycle) & (frame.controller == controller) & (frame.regen_allocation == alloc)]
    return float(row[f"net_energy_wh_{suffix}"].iloc[0]) if len(row) else np.nan

attribution = []
for cycle in sorted(merged.cycle.unique()):
    for suffix in ("python", "matlab"):
        base = energy(merged, cycle, "Normal Driving", 0.45, suffix)
        attribution.append({
            "cycle": cycle, "source": suffix,
            "mpc90_vs_normal45_percent": 100 * (base - energy(merged, cycle, "Energy-Aware MPC", 0.9, suffix)) / base,
            "regen_part_percent": 100 * (base - energy(merged, cycle, "Normal Driving", 0.9, suffix)) / base,
            "mpc_vs_eco_both85_percent": 100 * (energy(merged, cycle, "Rule-Based Eco Driving", 0.85, suffix)
                                                - energy(merged, cycle, "Energy-Aware MPC", 0.85, suffix))
                                         / energy(merged, cycle, "Rule-Based Eco Driving", 0.85, suffix),
        })
attribution = pd.DataFrame(attribution)
attribution.to_csv(MATLAB / "matlab_python_attribution.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
labels = [f"{r.cycle}\n{r.controller.split()[0]} {int(100 * r.regen_allocation)}%" for r in merged.itertuples()]
x = np.arange(len(merged))
axes[0].bar(x - 0.2, merged.net_energy_wh_python, 0.4, label="Python")
axes[0].bar(x + 0.2, merged.net_energy_wh_matlab, 0.4, label="MATLAB")
axes[0].set_xticks(x, labels, rotation=90, fontsize=7)
axes[0].set(title="Net battery energy", ylabel="Wh")
axes[0].legend()
axes[1].bar(x, merged.net_energy_wh_diff_percent, color=np.where(merged["pass"], "tab:green", "tab:red"))
axes[1].axhline(0, color="k", linewidth=0.8)
axes[1].set_xticks(x, labels, rotation=90, fontsize=7)
axes[1].set(title="MATLAB minus Python (net energy)", ylabel="%")
fig.tight_layout()
fig.savefig(MATLAB / "matlab_python_comparison.png", dpi=170, bbox_inches="tight")

verdict = {
    "rows_compared": int(len(merged)),
    "rows_passed": int(merged["pass"].sum()),
    "all_passed": bool(merged["pass"].all()),
    "max_abs_energy_diff_percent_pid": float(merged.loc[~is_mpc, "net_energy_wh_diff_percent"].abs().max()),
    "max_abs_energy_diff_percent_mpc": float(merged.loc[is_mpc, "net_energy_wh_diff_percent"].abs().max()) if is_mpc.any() else None,
    "max_abs_rmse_diff_kmh": float(merged["rmse_abs_diff_kmh"].max()),
}
(MATLAB / "matlab_python_verdict.json").write_text(json.dumps(verdict, indent=2))
print(merged[keys + ["net_energy_wh_python", "net_energy_wh_matlab", "net_energy_wh_diff_percent",
                     "speed_tracking_rmse_kmh_python", "speed_tracking_rmse_kmh_matlab", "pass"]].round(4).to_string(index=False))
print(attribution.round(3).to_string(index=False))
print(json.dumps(verdict, indent=2))
