from __future__ import annotations

from dataclasses import asdict
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from core import ObjectiveConfig, SimulationConfig, calculate_objective, clone_config, simulate


DEFAULT_PARAMETER_RANGES = {
    "filter_dirty_dp_pa": (180.0, 350.0),
    "filter_max_days": (240.0, 540.0),
    "filter_exponent": (1.0, 2.0),
    "fouling_max_days": (365.0, 900.0),
    "max_cop_loss": (0.08, 0.30),
    "max_capacity_loss": (0.04, 0.20),
}


def latin_hypercube(n: int, d: int, seed: int = 42) -> np.ndarray:
    """Simple reproducible LHS in [0,1], without SciPy."""
    n = int(max(n, 1))
    d = int(max(d, 1))
    rng = np.random.default_rng(seed)
    out = np.empty((n, d), dtype=float)
    for j in range(d):
        cut = (np.arange(n) + rng.random(n)) / n
        rng.shuffle(cut)
        out[:, j] = cut
    return out


def _triangular_inverse(u: np.ndarray, low: float, mode: float, high: float) -> np.ndarray:
    if high <= low:
        return np.full_like(u, low, dtype=float)
    mode = float(np.clip(mode, low, high))
    c = (mode - low) / (high - low)
    left = low + np.sqrt(u * (high - low) * (mode - low)) if mode > low else np.full_like(u, low)
    right = high - np.sqrt((1 - u) * (high - low) * (high - mode)) if mode < high else np.full_like(u, high)
    return np.where(u < c, left, right)


def sample_parameter_space(
    ranges: Dict[str, Tuple[float, float]],
    n: int,
    method: str = "Latin Hypercube",
    seed: int = 42,
    distribution: str = "Uniform",
    modes: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    keys = list(ranges.keys())
    n = int(max(n, 1))
    rng = np.random.default_rng(seed)
    if method == "Latin Hypercube":
        u = latin_hypercube(n, len(keys), seed)
    else:
        u = rng.random((n, len(keys)))

    data = {}
    modes = modes or {}
    for j, key in enumerate(keys):
        lo, hi = map(float, ranges[key])
        if hi < lo:
            lo, hi = hi, lo
        if distribution == "Triangular":
            mode = float(modes.get(key, (lo + hi) / 2.0))
            data[key] = _triangular_inverse(u[:, j], lo, mode, hi)
        else:
            data[key] = lo + u[:, j] * (hi - lo)
    return pd.DataFrame(data)


def run_samples(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    base_cfg: SimulationConfig,
    samples: pd.DataFrame,
    objective_cfg: Optional[ObjectiveConfig] = None,
    progress: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    total = len(samples)
    for i, (_, s) in enumerate(samples.iterrows(), start=1):
        changes = {k: float(v) for k, v in s.to_dict().items()}
        cfg = clone_config(base_cfg, **changes)
        _, summary = simulate(df, mapping, cfg)
        row = {"Run": i, **changes, **summary}
        if objective_cfg is not None:
            row["objective"] = calculate_objective(summary, objective_cfg)
        rows.append(row)
        if progress:
            progress(i, total)
    return pd.DataFrame(rows)


def spearman_sensitivity(
    runs: pd.DataFrame,
    parameter_names: Iterable[str],
    outputs: Iterable[str],
) -> pd.DataFrame:
    records = []
    for p in parameter_names:
        if p not in runs.columns:
            continue
        rp = runs[p].rank(method="average")
        for out in outputs:
            if out not in runs.columns:
                continue
            ro = runs[out].rank(method="average")
            corr = rp.corr(ro)
            records.append(
                {
                    "Parameter": p,
                    "Output": out,
                    "Spearman rho": float(corr) if pd.notna(corr) else np.nan,
                    "Absolute sensitivity": abs(float(corr)) if pd.notna(corr) else np.nan,
                }
            )
    return pd.DataFrame(records).sort_values(["Output", "Absolute sensitivity"], ascending=[True, False])


def uncertainty_percentiles(runs: pd.DataFrame, outputs: Iterable[str]) -> pd.DataFrame:
    records = []
    for out in outputs:
        if out not in runs.columns:
            continue
        x = pd.to_numeric(runs[out], errors="coerce").dropna()
        if len(x) == 0:
            continue
        records.append(
            {
                "Output": out,
                "Mean": float(x.mean()),
                "Std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                "P05": float(x.quantile(0.05)),
                "P25": float(x.quantile(0.25)),
                "P50": float(x.quantile(0.50)),
                "P75": float(x.quantile(0.75)),
                "P95": float(x.quantile(0.95)),
                "Min": float(x.min()),
                "Max": float(x.max()),
            }
        )
    return pd.DataFrame(records)


def optimize_maintenance_thresholds(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    base_cfg: SimulationConfig,
    objective_cfg: ObjectiveConfig,
    filter_thresholds: Iterable[float],
    fouling_thresholds: Iterable[float],
    progress: Optional[Callable[[int, int], None]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    fvals = [float(v) for v in filter_thresholds]
    cvals = [float(v) for v in fouling_thresholds]
    total = len(fvals) * len(cvals)
    rows = []
    k = 0
    for ft in fvals:
        for ct in cvals:
            k += 1
            cfg = clone_config(
                base_cfg,
                maintenance_strategy="Condition-based",
                filter_maint_threshold=ft,
                fouling_maint_threshold=ct,
            )
            _, summary = simulate(df, mapping, cfg)
            score = calculate_objective(summary, objective_cfg)
            rows.append(
                {
                    "Filter threshold": ft,
                    "Fouling threshold": ct,
                    "Objective": score,
                    **summary,
                }
            )
            if progress:
                progress(k, total)
    table = pd.DataFrame(rows).sort_values("Objective").reset_index(drop=True)
    return table, table.iloc[0].to_dict()


def _uniform_population(rng: np.random.Generator, bounds: Dict[str, Tuple[float, float]], n: int) -> pd.DataFrame:
    data = {}
    for k, (lo, hi) in bounds.items():
        lo, hi = float(lo), float(hi)
        if hi < lo:
            lo, hi = hi, lo
        data[k] = rng.uniform(lo, hi, size=n)
    return pd.DataFrame(data)


def iterative_elite_stochastic_search(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    base_cfg: SimulationConfig,
    objective_cfg: ObjectiveConfig,
    bounds: Dict[str, Tuple[float, float]],
    population: int = 40,
    generations: int = 10,
    elite_fraction: float = 0.20,
    exploration_fraction: float = 0.20,
    seed: int = 42,
    progress: Optional[Callable[[int, int], None]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """Transparent iterative elite stochastic search for joint EMS-maintenance decisions."""
    rng = np.random.default_rng(seed)
    keys = list(bounds.keys())
    population = int(np.clip(population, 8, 500))
    generations = int(np.clip(generations, 1, 100))
    elite_n = max(2, int(np.ceil(population * float(np.clip(elite_fraction, 0.05, 0.8)))))
    explore_n = max(1, int(np.ceil(population * float(np.clip(exploration_fraction, 0.0, 0.8)))))

    pop = _uniform_population(rng, bounds, population)
    all_rows = []
    history = []
    total_evals = population * generations
    eval_count = 0

    for gen in range(generations):
        evaluated = []
        for _, cand in pop.iterrows():
            changes = {k: float(cand[k]) for k in keys}
            changes["ems_enabled"] = True
            changes["maintenance_strategy"] = "Condition-based"
            cfg = clone_config(base_cfg, **changes)
            _, summary = simulate(df, mapping, cfg)
            score = calculate_objective(summary, objective_cfg)
            row = {"Generation": gen + 1, **changes, "Objective": score, **summary}
            evaluated.append(row)
            all_rows.append(row)
            eval_count += 1
            if progress:
                progress(eval_count, total_evals)

        ev = pd.DataFrame(evaluated).sort_values("Objective").reset_index(drop=True)
        best = ev.iloc[0]
        history.append(
            {
                "Generation": gen + 1,
                "Best Objective": float(best["Objective"]),
                "Median Objective": float(ev["Objective"].median()),
                **{f"Best {k}": float(best[k]) for k in keys},
            }
        )

        elite = ev.iloc[:elite_n]
        if gen == generations - 1:
            break

        center = elite[keys].mean().to_numpy(dtype=float)
        spread = elite[keys].std(ddof=0).fillna(0).to_numpy(dtype=float)
        ranges = np.array([abs(float(bounds[k][1]) - float(bounds[k][0])) for k in keys], dtype=float)
        floor = ranges * (0.18 * (0.72 ** gen) + 0.02)
        sigma = np.maximum(spread, floor)

        local_n = population - explore_n
        local = rng.normal(loc=center, scale=sigma, size=(local_n, len(keys)))
        for j, k in enumerate(keys):
            lo, hi = sorted(map(float, bounds[k]))
            local[:, j] = np.clip(local[:, j], lo, hi)
        local_df = pd.DataFrame(local, columns=keys)
        explore_df = _uniform_population(rng, bounds, explore_n)

        # Preserve the best known point explicitly.
        best_row = pd.DataFrame([{k: float(best[k]) for k in keys}])
        pop = pd.concat([best_row, local_df, explore_df], ignore_index=True).iloc[:population].copy()

    all_df = pd.DataFrame(all_rows).sort_values("Objective").reset_index(drop=True)
    hist_df = pd.DataFrame(history)
    return all_df, hist_df, all_df.iloc[0].to_dict()


def default_ems_bounds() -> Dict[str, Tuple[float, float]]:
    return {
        "zone_setpoint_offset_c": (0.0, 2.0),
        "chw_reset_c": (0.0, 3.0),
        "fan_static_pressure_ratio": (0.75, 1.00),
        "filter_maint_threshold": (0.50, 0.95),
        "fouling_maint_threshold": (0.50, 0.95),
    }
