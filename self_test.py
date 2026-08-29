from __future__ import annotations

import sys
from pathlib import Path

from analysis_tools import default_ems_bounds, iterative_elite_stochastic_search, optimize_maintenance_thresholds, run_samples, sample_parameter_space
from core import ObjectiveConfig, SimulationConfig, clean_designbuilder_df, infer_columns, read_csv_robust, simulate


def main(path: str):
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"File not found: {p}")
    raw = read_csv_robust(p)
    df, _ = clean_designbuilder_df(raw)
    mapping = infer_columns(df)
    print("Rows:", len(df))
    print("Date range:", df["Date/Time"].min(), "to", df["Date/Time"].max())
    print("Cooling column:", mapping.get("cooling_energy"))
    print("Fan column:", mapping.get("fan_energy"))
    cfg = SimulationConfig()
    obj = ObjectiveConfig()
    _, summary = simulate(df, mapping, cfg)
    print("Scenario simulation: PASS")
    print("Original HVAC kWh:", round(summary["original_healthy_hvac_kwh"], 2))
    print("Degraded HVAC kWh:", round(summary["degraded_ems_hvac_kwh"], 2))

    samples = sample_parameter_space({"filter_dirty_dp_pa": (180, 300), "max_cop_loss": (0.08, 0.25)}, 10, seed=42)
    run_samples(df, mapping, cfg, samples, obj)
    print("Sampling/sensitivity engine: PASS")

    optimize_maintenance_thresholds(df, mapping, cfg, obj, [0.6, 0.8], [0.6, 0.8])
    print("Maintenance optimizer: PASS")

    iterative_elite_stochastic_search(df, mapping, cfg, obj, default_ems_bounds(), population=8, generations=2, seed=42)
    print("Joint EMS optimizer: PASS")
    print("ALL CORE TESTS PASSED")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit('Usage: python self_test.py "path/to/ALL DATA.csv"')
    main(sys.argv[1])
