import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from analysis_tools import (
    iterative_elite_stochastic_search,
    optimize_maintenance_thresholds,
    run_samples,
    sample_parameter_space,
    spearman_sensitivity,
    uncertainty_percentiles,
)
from core import ObjectiveConfig, SimulationConfig, clean_designbuilder_df, infer_columns, read_csv_robust, simulate


def run_all(data_path):
    raw = read_csv_robust(data_path)
    df, _ = clean_designbuilder_df(raw)
    mapping = infer_columns(df)
    assert len(df) > 100
    assert mapping["cooling_energy"]
    assert mapping["fan_energy"]

    cfg = SimulationConfig(electricity_price_per_kwh=0.15, filter_maintenance_cost=100, fouling_maintenance_cost=300)
    daily, summary = simulate(df, mapping, cfg)
    assert len(daily) == len(df)
    assert summary["degraded_ems_hvac_kwh"] > 0

    ranges = {
        "filter_dirty_dp_pa": (180.0, 320.0),
        "filter_max_days": (250.0, 500.0),
        "fouling_max_days": (400.0, 800.0),
        "max_cop_loss": (0.08, 0.25),
    }
    samples = sample_parameter_space(ranges, 20, "Latin Hypercube", 42)
    runs = run_samples(df, mapping, cfg, samples, ObjectiveConfig())
    sens = spearman_sensitivity(runs, ranges.keys(), ["degradation_penalty_kwh", "objective"])
    pct = uncertainty_percentiles(runs, ["degradation_penalty_kwh", "objective"])
    assert len(runs) == 20
    assert len(sens) > 0
    assert len(pct) == 2

    grid, best = optimize_maintenance_thresholds(
        df, mapping, cfg, ObjectiveConfig(), [0.6, 0.8], [0.6, 0.8]
    )
    assert len(grid) == 4
    assert "Objective" in best

    bounds = {
        "zone_setpoint_offset_c": (0.0, 1.0),
        "chw_reset_c": (0.0, 1.5),
        "fan_static_pressure_ratio": (0.85, 1.0),
        "filter_maint_threshold": (0.6, 0.9),
        "fouling_maint_threshold": (0.6, 0.9),
    }
    allruns, hist, best = iterative_elite_stochastic_search(
        df, mapping, cfg, ObjectiveConfig(), bounds, population=8, generations=2, seed=7
    )
    assert len(allruns) == 16
    assert len(hist) == 2
    assert np.isfinite(best["Objective"])
    print("ALL TESTS PASSED")
    print("rows", len(df))
    print("baseline/degraded", summary["original_healthy_hvac_kwh"], summary["degraded_ems_hvac_kwh"])
    print("best maintenance", best)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tests/test_core.py <ALL DATA.csv>")
    run_all(sys.argv[1])
