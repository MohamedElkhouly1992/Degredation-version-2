from __future__ import annotations

import io
from dataclasses import asdict, dataclass, replace
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

DATE_CANDIDATES = ["Date/Time", "Date", "Datetime", "Timestamp", "Time"]


def _clean_columns(cols):
    return [str(c).strip().replace("\ufeff", "") for c in cols]


def read_csv_robust(file_or_path) -> pd.DataFrame:
    """Read DesignBuilder-style CSV with encoding robustness."""
    raw = None
    if hasattr(file_or_path, "getvalue"):
        raw = file_or_path.getvalue()
    elif hasattr(file_or_path, "read"):
        raw = file_or_path.read()
        try:
            file_or_path.seek(0)
        except Exception:
            pass
    if isinstance(raw, str):
        raw = raw.encode("utf-8", errors="ignore")

    last_err = None
    for enc in ["utf-8-sig", "utf-8", "cp1252", "latin1"]:
        try:
            if raw is not None:
                df = pd.read_csv(io.BytesIO(raw), encoding=enc)
            else:
                df = pd.read_csv(file_or_path, encoding=enc)
            df.columns = _clean_columns(df.columns)
            df = df.loc[:, [c for c in df.columns if not c.lower().startswith("unnamed")]]
            return df
        except Exception as e:
            last_err = e
    raise ValueError(f"Could not read CSV. Last error: {last_err}")


def clean_designbuilder_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Remove unit/summary rows, parse date, and coerce numeric data."""
    df = df.copy()
    units: Dict[str, str] = {}
    if len(df.columns) == 0:
        raise ValueError("CSV has no columns.")
    date_col = next((c for c in DATE_CANDIDATES if c in df.columns), df.columns[0])

    if len(df):
        first_date = pd.to_datetime(df.iloc[0][date_col], errors="coerce")
        if pd.isna(first_date):
            for c in df.columns:
                v = df.iloc[0][c]
                if pd.notna(v):
                    units[c] = str(v).strip()
            df = df.iloc[1:].copy()

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df[df[date_col].notna()].copy()
    for c in df.columns:
        if c != date_col:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.sort_values(date_col).drop_duplicates(subset=[date_col]).reset_index(drop=True)
    if date_col != "Date/Time":
        df = df.rename(columns={date_col: "Date/Time"})
    return df, units


def merge_frames(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Outer merge cleaned CSVs by date; duplicate variables are coalesced."""
    merged = None
    for name, df in frames.items():
        if merged is None:
            merged = df.copy()
            continue
        suffix = f"__{name}"
        merged = pd.merge(merged, df, on="Date/Time", how="outer", suffixes=("", suffix))
        for c in list(merged.columns):
            if suffix in c:
                base = c.split(suffix)[0]
                if base in merged.columns:
                    merged[base] = merged[base].combine_first(merged[c])
                    merged.drop(columns=[c], inplace=True)
                else:
                    merged.rename(columns={c: base}, inplace=True)
    if merged is None:
        return pd.DataFrame(columns=["Date/Time"])
    return merged.sort_values("Date/Time").reset_index(drop=True)


def infer_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    def pick(names):
        for n in names:
            if n in df.columns:
                return n
        for c in df.columns:
            cl = c.lower()
            if any(n.lower() in cl for n in names):
                return c
        return None

    return {
        "cooling_energy": pick(["Cooling (Electricity)", "Cooling Electricity", "Cooling Energy"]),
        "fan_energy": pick(["System Fans", "Fan Energy", "Fans"]),
        "pump_energy": pick(["System Pumps", "Pump Energy", "Pumps"]),
        "aux_energy": pick(["Auxiliary Energy", "Aux Energy"]),
        "chiller_load": pick(["Chiller Load", "Cooling Load", "Total Cooling"]),
        "oat": pick(["Outside Dry-Bulb Temperature", "Outdoor Dry-Bulb Temperature", "Outdoor Temperature"]),
        "rh": pick(["Relative Humidity", "RH"]),
        "operative_temp": pick(["Operative Temperature"]),
        "air_temp": pick(["Air Temperature", "Zone Air Temperature"]),
        "vent_rate": pick(["Mech Vent + Nat Vent + Infiltration", "Mechanical Ventilation", "Ventilation"]),
        "co2": pick(["CO2 Emissions", "CO2"]),
    }


@dataclass
class SimulationConfig:
    # Degradation physics / scenario assumptions
    filter_mode: str = "VFD / constant airflow"
    filter_growth: str = "Load-weighted"
    fouling_growth: str = "Load-weighted"
    fan_total_static_pa: float = 500.0
    filter_clean_dp_pa: float = 100.0
    filter_dirty_dp_pa: float = 250.0
    filter_max_days: float = 365.0
    filter_exponent: float = 1.35
    constant_speed_airflow_loss_at_full_deg: float = 0.12
    max_fan_energy_penalty: float = 0.50
    fouling_max_days: float = 540.0
    fouling_exponent: float = 1.25
    max_cop_loss: float = 0.18
    max_capacity_loss: float = 0.10

    # Maintenance
    maintenance_strategy: str = "Condition-based"
    fixed_filter_interval_days: int = 180
    fixed_fouling_interval_days: int = 365
    filter_maint_threshold: float = 0.85
    fouling_maint_threshold: float = 0.80
    filter_restore_fraction: float = 1.0
    fouling_restore_fraction: float = 0.95
    filter_maintenance_cost: float = 0.0
    fouling_maintenance_cost: float = 0.0

    # EMS proxy controls (all applied transparently to healthy DB baseline)
    ems_enabled: bool = False
    zone_setpoint_offset_c: float = 0.0
    chw_reset_c: float = 0.0
    fan_static_pressure_ratio: float = 1.0
    zone_setpoint_cooling_saving_per_c: float = 0.055
    chw_cooling_saving_per_c: float = 0.020
    chw_capacity_loss_per_c: float = 0.012
    fan_static_power_exponent: float = 1.50

    # Comfort proxy / limits
    comfort_proxy_enabled: bool = True
    comfort_low_c: float = 22.0
    comfort_high_c: float = 26.0
    temp_penalty_c_at_full_capacity_loss: float = 1.5
    airflow_temp_penalty_c_at_full_loss: float = 2.0

    # Economics / carbon
    electricity_price_per_kwh: float = 0.0
    electricity_ef_kg_per_kwh: float = 0.606
    carbon_price_per_tonne: float = 0.0
    comfort_penalty_cost_per_degree_day: float = 0.0


@dataclass
class ObjectiveConfig:
    mode: str = "Weighted research score"
    weight_energy: float = 0.50
    weight_maintenance: float = 0.20
    weight_comfort: float = 0.20
    weight_carbon: float = 0.10
    reference_maintenance_events_per_year: float = 6.0
    reference_comfort_degree_days_per_day: float = 1.0


def config_to_dict(cfg: SimulationConfig) -> Dict[str, object]:
    return asdict(cfg)


def _normalized_intensity(x: pd.Series) -> np.ndarray:
    arr = np.abs(pd.to_numeric(x, errors="coerce").fillna(0).to_numpy(dtype=float))
    pos = arr[arr > 0]
    if len(pos) == 0:
        return np.zeros(len(arr))
    ref = np.nanpercentile(pos, 90)
    if ref <= 0:
        return np.zeros(len(arr))
    return np.clip(arr / ref, 0, 1.5)


def _accumulate_state(prev: float, daily_rate: float, intensity: float) -> float:
    factor = 0.20 + 0.80 * max(float(intensity), 0.0)
    return float(np.clip(prev + daily_rate * factor, 0.0, 1.5))


def _safe_numeric(d: pd.DataFrame, col: Optional[str], n: int) -> np.ndarray:
    if not col or col not in d.columns:
        return np.zeros(n, dtype=float)
    return pd.to_numeric(d[col], errors="coerce").fillna(0).to_numpy(dtype=float)


def _ems_multipliers(cfg: SimulationConfig) -> Tuple[float, float, float]:
    if not cfg.ems_enabled:
        return 1.0, 1.0, 1.0

    cooling_saving = (
        max(cfg.zone_setpoint_offset_c, -5.0) * cfg.zone_setpoint_cooling_saving_per_c
        + max(cfg.chw_reset_c, -5.0) * cfg.chw_cooling_saving_per_c
    )
    cooling_mult = float(np.clip(1.0 - cooling_saving, 0.50, 1.50))

    static_ratio = float(np.clip(cfg.fan_static_pressure_ratio, 0.50, 1.50))
    fan_mult = float(np.clip(static_ratio ** max(cfg.fan_static_power_exponent, 0.1), 0.25, 2.0))

    chw_capacity_mult = float(
        np.clip(1.0 - max(cfg.chw_reset_c, 0.0) * max(cfg.chw_capacity_loss_per_c, 0.0), 0.60, 1.0)
    )
    return cooling_mult, fan_mult, chw_capacity_mult


def simulate(
    df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    cfg: SimulationConfig,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Simulate degradation, maintenance, and optional EMS controls over a healthy DB baseline."""
    d = df.copy().sort_values("Date/Time").reset_index(drop=True)
    n = len(d)
    if n == 0:
        raise ValueError("No valid dated rows were found.")

    ce = mapping.get("cooling_energy")
    fe = mapping.get("fan_energy")
    qcol = mapping.get("chiller_load")
    if ce is None or fe is None:
        raise ValueError("Cooling electricity and System Fans columns are required.")

    cooling_original = np.clip(_safe_numeric(d, ce, n), 0, None)
    fan_original = np.clip(_safe_numeric(d, fe, n), 0, None)
    q = np.abs(_safe_numeric(d, qcol, n)) if qcol else np.zeros(n)

    cooling_ems_mult, fan_ems_mult, chw_capacity_mult = _ems_multipliers(cfg)
    cooling_healthy_ems = cooling_original * cooling_ems_mult
    fan_healthy_ems = fan_original * fan_ems_mult

    fan_int = _normalized_intensity(pd.Series(fan_original))
    cool_int = _normalized_intensity(pd.Series(q if np.any(q) else cooling_original))

    filt = np.zeros(n)
    foul = np.zeros(n)
    fan_deg = np.zeros(n)
    cool_deg = np.zeros(n)
    airflow_ratio = np.ones(n)
    cap_ratio = np.ones(n)
    cop_ratio = np.ones(n)
    filter_maint = np.zeros(n, dtype=int)
    foul_maint = np.zeros(n, dtype=int)
    dp_filter = np.zeros(n)
    dp_total = np.zeros(n)
    temp_penalty = np.zeros(n)
    temp_adjusted = np.full(n, np.nan)
    comfort_violation = np.zeros(n)

    fstate = 0.0
    cstate = 0.0
    days_since_f = 0
    days_since_c = 0
    f_daily = 1.0 / max(float(cfg.filter_max_days), 1.0)
    c_daily = 1.0 / max(float(cfg.fouling_max_days), 1.0)
    static = max(float(cfg.fan_total_static_pa), 1.0)
    fclean = max(float(cfg.filter_clean_dp_pa), 0.0)
    fdirty = max(float(cfg.filter_dirty_dp_pa), fclean)

    tcol = mapping.get("operative_temp") or mapping.get("air_temp")
    base_temp = None
    if tcol and tcol in d.columns:
        base_temp = pd.to_numeric(d[tcol], errors="coerce").to_numpy(dtype=float)

    for i in range(n):
        days_since_f += 1
        days_since_c += 1
        fint = fan_int[i] if cfg.filter_growth == "Load-weighted" else 1.0
        cint = cool_int[i] if cfg.fouling_growth == "Load-weighted" else 1.0
        fstate = _accumulate_state(fstate, f_daily, fint)
        cstate = _accumulate_state(cstate, c_daily, cint)

        do_f = False
        do_c = False
        if cfg.maintenance_strategy == "Condition-based":
            do_f = fstate >= float(cfg.filter_maint_threshold)
            do_c = cstate >= float(cfg.fouling_maint_threshold)
        elif cfg.maintenance_strategy == "Fixed interval":
            do_f = days_since_f >= max(int(cfg.fixed_filter_interval_days), 1)
            do_c = days_since_c >= max(int(cfg.fixed_fouling_interval_days), 1)

        if do_f:
            fstate = max(0.0, fstate * (1.0 - float(np.clip(cfg.filter_restore_fraction, 0, 1))))
            days_since_f = 0
            filter_maint[i] = 1
        if do_c:
            cstate = max(0.0, cstate * (1.0 - float(np.clip(cfg.fouling_restore_fraction, 0, 1))))
            days_since_c = 0
            foul_maint[i] = 1

        fs = float(np.clip(fstate, 0, 1))
        cs = float(np.clip(cstate, 0, 1))
        filt[i] = fs
        foul[i] = cs

        dp_f = fclean + (fdirty - fclean) * (fs ** max(float(cfg.filter_exponent), 0.1))
        dp_filter[i] = dp_f
        dp_total[i] = static + (dp_f - fclean)

        if cfg.filter_mode == "VFD / constant airflow":
            pressure_ratio = dp_total[i] / static
            pressure_ratio = min(pressure_ratio, 1.0 + max(float(cfg.max_fan_energy_penalty), 0.0))
            fan_deg[i] = fan_healthy_ems[i] * pressure_ratio
            airflow_ratio[i] = 1.0
        else:
            loss = max(float(cfg.constant_speed_airflow_loss_at_full_deg), 0.0) * fs
            airflow_ratio[i] = max(0.50, 1.0 - loss)
            fan_deg[i] = fan_healthy_ems[i] * (airflow_ratio[i] ** 3)

        cop_loss = max(float(cfg.max_cop_loss), 0.0) * (cs ** max(float(cfg.fouling_exponent), 0.1))
        foul_cap_loss = max(float(cfg.max_capacity_loss), 0.0) * (cs ** max(float(cfg.fouling_exponent), 0.1))
        cop_ratio[i] = max(0.35, 1.0 - cop_loss)
        cap_ratio[i] = max(0.35, (1.0 - foul_cap_loss) * chw_capacity_mult)
        cool_deg[i] = cooling_healthy_ems[i] / cop_ratio[i] if cooling_healthy_ems[i] > 0 else 0.0

        if cfg.comfort_proxy_enabled:
            capacity_loss_fraction = max(0.0, 1.0 - cap_ratio[i])
            airflow_loss_fraction = max(0.0, 1.0 - airflow_ratio[i])
            tpen = (
                max(float(cfg.temp_penalty_c_at_full_capacity_loss), 0.0) * capacity_loss_fraction
                + max(float(cfg.airflow_temp_penalty_c_at_full_loss), 0.0) * airflow_loss_fraction
            )
            temp_penalty[i] = tpen
            if base_temp is not None and np.isfinite(base_temp[i]):
                temp_adjusted[i] = base_temp[i] + float(cfg.zone_setpoint_offset_c if cfg.ems_enabled else 0.0) + tpen
                comfort_violation[i] = max(float(cfg.comfort_low_c) - temp_adjusted[i], 0.0) + max(
                    temp_adjusted[i] - float(cfg.comfort_high_c), 0.0
                )
            else:
                # Explicit proxy when no zone temperature is available.
                comfort_violation[i] = max(float(cfg.zone_setpoint_offset_c if cfg.ems_enabled else 0.0), 0.0) + tpen

    d["Filter Degradation Index"] = filt
    d["Fouling Degradation Index"] = foul
    d["Sim Filter ΔP (Pa)"] = dp_filter
    d["Sim Total Static Pressure (Pa)"] = dp_total
    d["Airflow Ratio"] = airflow_ratio
    d["COP Ratio"] = cop_ratio
    d["Cooling Capacity Ratio"] = cap_ratio

    d["Original Healthy Fan Electricity (kWh)"] = fan_original
    d["EMS Healthy Fan Electricity (kWh)"] = fan_healthy_ems
    d["Degraded EMS Fan Electricity (kWh)"] = fan_deg
    d["Original Healthy Cooling Electricity (kWh)"] = cooling_original
    d["EMS Healthy Cooling Electricity (kWh)"] = cooling_healthy_ems
    d["Degraded EMS Cooling Electricity (kWh)"] = cool_deg

    d["EMS Fan Saving vs Original (kWh)"] = fan_original - fan_healthy_ems
    d["EMS Cooling Saving vs Original (kWh)"] = cooling_original - cooling_healthy_ems
    d["Filter Degradation Penalty vs EMS Healthy (kWh)"] = fan_deg - fan_healthy_ems
    d["Fouling Degradation Penalty vs EMS Healthy (kWh)"] = cool_deg - cooling_healthy_ems
    d["Total Degradation Penalty vs EMS Healthy (kWh)"] = (
        d["Filter Degradation Penalty vs EMS Healthy (kWh)"]
        + d["Fouling Degradation Penalty vs EMS Healthy (kWh)"]
    )
    d["Net HVAC Saving vs Original Healthy (kWh)"] = (
        fan_original + cooling_original - fan_deg - cool_deg
    )
    d["Filter Maintenance"] = filter_maint
    d["Fouling Maintenance"] = foul_maint

    if cfg.comfort_proxy_enabled:
        d["Sim Temperature Penalty (°C)"] = temp_penalty
        d["Temperature-band Violation (degree-day proxy)"] = comfort_violation
        if base_temp is not None:
            d["Sim Adjusted Operative/Air Temperature (°C)"] = temp_adjusted

    original_hvac = float(fan_original.sum() + cooling_original.sum())
    ems_healthy_hvac = float(fan_healthy_ems.sum() + cooling_healthy_ems.sum())
    degraded_ems_hvac = float(fan_deg.sum() + cool_deg.sum())
    degradation_penalty = degraded_ems_hvac - ems_healthy_hvac
    net_saving = original_hvac - degraded_ems_hvac

    filter_events = int(filter_maint.sum())
    fouling_events = int(foul_maint.sum())
    years = max((d["Date/Time"].max() - d["Date/Time"].min()).days / 365.25, n / 365.0, 1e-9)

    maintenance_cost = (
        filter_events * float(cfg.filter_maintenance_cost)
        + fouling_events * float(cfg.fouling_maintenance_cost)
    )
    total_energy_cost = degraded_ems_hvac * float(cfg.electricity_price_per_kwh)
    original_energy_cost = original_hvac * float(cfg.electricity_price_per_kwh)
    total_co2_kg = degraded_ems_hvac * float(cfg.electricity_ef_kg_per_kwh)
    original_co2_kg = original_hvac * float(cfg.electricity_ef_kg_per_kwh)
    carbon_cost = total_co2_kg / 1000.0 * float(cfg.carbon_price_per_tonne)
    comfort_degree_days = float(comfort_violation.sum()) if cfg.comfort_proxy_enabled else 0.0
    comfort_cost = comfort_degree_days * float(cfg.comfort_penalty_cost_per_degree_day)
    total_operating_cost = total_energy_cost + maintenance_cost + carbon_cost + comfort_cost

    mask = (q > 0) & (cooling_original > 0)
    original_cop = float(q[mask].sum() / cooling_original[mask].sum()) if mask.any() else np.nan
    ems_healthy_cop = (
        float(q[mask].sum() / cooling_healthy_ems[mask].sum())
        if mask.any() and cooling_healthy_ems[mask].sum() > 0
        else np.nan
    )
    degraded_cop = (
        float(q[mask].sum() / cool_deg[mask].sum())
        if mask.any() and cool_deg[mask].sum() > 0
        else np.nan
    )

    summary = {
        "rows": int(n),
        "years_equivalent": float(years),
        "original_healthy_hvac_kwh": original_hvac,
        "ems_healthy_hvac_kwh": ems_healthy_hvac,
        "degraded_ems_hvac_kwh": degraded_ems_hvac,
        "degradation_penalty_kwh": degradation_penalty,
        "degradation_penalty_pct_of_ems_healthy": 100.0 * degradation_penalty / ems_healthy_hvac if ems_healthy_hvac > 0 else np.nan,
        "net_hvac_saving_vs_original_kwh": net_saving,
        "net_hvac_saving_vs_original_pct": 100.0 * net_saving / original_hvac if original_hvac > 0 else np.nan,
        "filter_events": filter_events,
        "fouling_events": fouling_events,
        "maintenance_events_total": filter_events + fouling_events,
        "maintenance_events_per_year": (filter_events + fouling_events) / years,
        "maintenance_cost": float(maintenance_cost),
        "total_energy_cost": float(total_energy_cost),
        "original_energy_cost": float(original_energy_cost),
        "total_co2_kg": float(total_co2_kg),
        "original_co2_kg": float(original_co2_kg),
        "carbon_cost": float(carbon_cost),
        "comfort_degree_days": float(comfort_degree_days),
        "comfort_degree_days_per_day": float(comfort_degree_days / n),
        "comfort_cost": float(comfort_cost),
        "total_operating_cost": float(total_operating_cost),
        "original_seasonal_cop": original_cop,
        "ems_healthy_seasonal_cop": ems_healthy_cop,
        "degraded_ems_seasonal_cop": degraded_cop,
        "max_filter_index": float(np.nanmax(filt)),
        "max_fouling_index": float(np.nanmax(foul)),
        "mean_filter_index": float(np.nanmean(filt)),
        "mean_fouling_index": float(np.nanmean(foul)),
        "mean_airflow_ratio": float(np.nanmean(airflow_ratio)),
        "mean_cop_ratio": float(np.nanmean(cop_ratio)),
        "zone_setpoint_offset_c": float(cfg.zone_setpoint_offset_c if cfg.ems_enabled else 0.0),
        "chw_reset_c": float(cfg.chw_reset_c if cfg.ems_enabled else 0.0),
        "fan_static_pressure_ratio": float(cfg.fan_static_pressure_ratio if cfg.ems_enabled else 1.0),
    }
    return d, summary


def calculate_objective(summary: Dict[str, float], cfg: ObjectiveConfig) -> float:
    """Calculate economic or dimensionless research objective."""
    if cfg.mode == "Economic objective":
        return float(summary["total_operating_cost"])

    base_energy = max(float(summary["original_healthy_hvac_kwh"]), 1e-9)
    energy_ratio = float(summary["degraded_ems_hvac_kwh"]) / base_energy
    carbon_ratio = float(summary["total_co2_kg"]) / max(float(summary["original_co2_kg"]), 1e-9)
    maint_norm = float(summary["maintenance_events_per_year"]) / max(
        float(cfg.reference_maintenance_events_per_year), 1e-9
    )
    comfort_norm = float(summary["comfort_degree_days_per_day"]) / max(
        float(cfg.reference_comfort_degree_days_per_day), 1e-9
    )
    return float(
        cfg.weight_energy * energy_ratio
        + cfg.weight_maintenance * maint_norm
        + cfg.weight_comfort * comfort_norm
        + cfg.weight_carbon * carbon_ratio
    )


def annual_summary(result: pd.DataFrame) -> pd.DataFrame:
    x = result.copy()
    x["Year"] = pd.to_datetime(x["Date/Time"]).dt.year
    cols = [
        "Original Healthy Fan Electricity (kWh)",
        "EMS Healthy Fan Electricity (kWh)",
        "Degraded EMS Fan Electricity (kWh)",
        "Original Healthy Cooling Electricity (kWh)",
        "EMS Healthy Cooling Electricity (kWh)",
        "Degraded EMS Cooling Electricity (kWh)",
        "Total Degradation Penalty vs EMS Healthy (kWh)",
        "Net HVAC Saving vs Original Healthy (kWh)",
        "Filter Maintenance",
        "Fouling Maintenance",
        "Temperature-band Violation (degree-day proxy)",
    ]
    present = [c for c in cols if c in x.columns]
    return x.groupby("Year", as_index=False)[present].sum()


def baseline_kpis(df: pd.DataFrame, mapping: Dict[str, Optional[str]]) -> Dict[str, float]:
    d = df.copy()
    n = len(d)
    ce = mapping.get("cooling_energy")
    fe = mapping.get("fan_energy")
    qcol = mapping.get("chiller_load")
    if ce is None or fe is None:
        raise ValueError("Cooling electricity and fan electricity are required.")
    cooling = np.clip(_safe_numeric(d, ce, n), 0, None)
    fan = np.clip(_safe_numeric(d, fe, n), 0, None)
    pump = np.clip(_safe_numeric(d, mapping.get("pump_energy"), n), 0, None)
    aux = np.clip(_safe_numeric(d, mapping.get("aux_energy"), n), 0, None)
    q = np.abs(_safe_numeric(d, qcol, n)) if qcol else np.zeros(n)
    mask = (q > 0) & (cooling > 0)
    cop = float(q[mask].sum() / cooling[mask].sum()) if mask.any() else np.nan
    return {
        "rows": n,
        "cooling_kwh": float(cooling.sum()),
        "fan_kwh": float(fan.sum()),
        "pump_kwh": float(pump.sum()),
        "aux_kwh": float(aux.sum()),
        "cooling_fan_kwh": float(cooling.sum() + fan.sum()),
        "seasonal_cop": cop,
        "date_min": d["Date/Time"].min(),
        "date_max": d["Date/Time"].max(),
    }


def build_excel_bytes(
    result: pd.DataFrame,
    summary: Dict[str, float],
    annual: pd.DataFrame,
    assumptions: pd.DataFrame,
    extra_sheets: Optional[Dict[str, pd.DataFrame]] = None,
) -> bytes:
    bio = io.BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as w:
        result.to_excel(w, index=False, sheet_name="Daily Simulation")
        annual.to_excel(w, index=False, sheet_name="Annual Summary")
        pd.DataFrame([summary]).to_excel(w, index=False, sheet_name="KPI Summary")
        assumptions.to_excel(w, index=False, sheet_name="Assumptions")
        if extra_sheets:
            used = {"Daily Simulation", "Annual Summary", "KPI Summary", "Assumptions"}
            for name, frame in extra_sheets.items():
                safe = str(name)[:31]
                if safe in used:
                    safe = (safe[:27] + "_2")[:31]
                used.add(safe)
                frame.to_excel(w, index=False, sheet_name=safe)
    return bio.getvalue()


def clone_config(cfg: SimulationConfig, **changes) -> SimulationConfig:
    return replace(cfg, **changes)
