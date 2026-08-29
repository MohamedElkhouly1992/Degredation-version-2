from __future__ import annotations

import io
from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from analysis_tools import (
    DEFAULT_PARAMETER_RANGES,
    default_ems_bounds,
    iterative_elite_stochastic_search,
    optimize_maintenance_thresholds,
    run_samples,
    sample_parameter_space,
    spearman_sensitivity,
    uncertainty_percentiles,
)
from core import (
    ObjectiveConfig,
    SimulationConfig,
    annual_summary,
    baseline_kpis,
    build_excel_bytes,
    calculate_objective,
    clean_designbuilder_df,
    infer_columns,
    merge_frames,
    read_csv_robust,
    simulate,
)

st.set_page_config(page_title="HVAC Degradation + EMS Optimizer V2", page_icon="⚙️", layout="wide")

st.title("HVAC Degradation + EMS Optimization Platform — V2")
st.caption(
    "Healthy DesignBuilder data → simulated filter clogging & fouling → sensitivity/uncertainty → maintenance optimization → joint degradation-aware EMS optimization"
)

with st.expander("Scientific-use statement", expanded=False):
    st.markdown(
        """
This platform **does not infer measured degradation** when filter ΔP, airflow, coil UA, or field maintenance data are absent.
Uploaded DesignBuilder values remain the healthy/reference baseline. Degradation and EMS response coefficients are explicit scenario assumptions that must be reported and, where possible, justified from literature/manufacturer data or future measurements.
"""
    )

# --------------------------- Data loader ---------------------------
st.sidebar.header("1. Healthy DesignBuilder data")
files = st.sidebar.file_uploader(
    "Upload ALL DATA.csv or multiple DesignBuilder CSV files",
    type=["csv"],
    accept_multiple_files=True,
    help="If several files are uploaded they are cleaned and merged by Date/Time.",
)

if not files:
    st.info("Upload your healthy DesignBuilder CSV file(s) in the sidebar to start.")
    st.stop()

frames = {}
unit_maps = {}
errors = []
for f in files:
    try:
        raw = read_csv_robust(f)
        clean, units = clean_designbuilder_df(raw)
        frames[f.name] = clean
        unit_maps[f.name] = units
    except Exception as e:
        errors.append(f"{f.name}: {e}")

if errors:
    st.error("Some files could not be read:\n\n" + "\n\n".join(errors))
if not frames:
    st.stop()

df = merge_frames(frames)
mapping = infer_columns(df)

# --------------------------- Column mapping ---------------------------
st.sidebar.header("2. Column mapping")
numcols = [c for c in df.columns if c != "Date/Time" and pd.api.types.is_numeric_dtype(df[c])]


def map_select(label, key, required=False):
    options = ["<none>"] + numcols
    auto = mapping.get(key)
    idx = options.index(auto) if auto in options else 0
    val = st.sidebar.selectbox(label, options, index=idx, key=f"map_{key}")
    mapping[key] = None if val == "<none>" else val
    if required and mapping[key] is None:
        st.sidebar.warning(f"{label} is required.")


map_select("Cooling electricity (kWh)", "cooling_energy", True)
map_select("Fan electricity (kWh)", "fan_energy", True)
map_select("Chiller thermal load (kWh)", "chiller_load")
map_select("Pump electricity (kWh)", "pump_energy")
map_select("Auxiliary electricity (kWh)", "aux_energy")
map_select("Outdoor dry-bulb (°C)", "oat")
map_select("Operative temperature (°C)", "operative_temp")
map_select("Air temperature (°C)", "air_temp")
map_select("Relative humidity (%)", "rh")

if mapping["cooling_energy"] is None or mapping["fan_energy"] is None:
    st.error("Map Cooling electricity and Fan electricity in the sidebar.")
    st.stop()

# --------------------------- Scenario configuration ---------------------------
st.sidebar.header("3. Degradation scenario")
preset = st.sidebar.selectbox("Preset", ["Mild", "Moderate", "Severe", "Custom"], index=1)
PRESETS = {
    "Mild": dict(filter_dirty_dp_pa=180.0, filter_max_days=480.0, max_cop_loss=0.08, max_capacity_loss=0.04, fouling_max_days=720.0),
    "Moderate": dict(filter_dirty_dp_pa=250.0, filter_max_days=365.0, max_cop_loss=0.18, max_capacity_loss=0.10, fouling_max_days=540.0),
    "Severe": dict(filter_dirty_dp_pa=350.0, filter_max_days=240.0, max_cop_loss=0.30, max_capacity_loss=0.20, fouling_max_days=365.0),
}
p = PRESETS.get(preset, PRESETS["Moderate"])

filter_mode = st.sidebar.selectbox("Fan response", ["VFD / constant airflow", "Constant-speed / airflow-loss proxy"])
filter_growth = st.sidebar.selectbox("Filter progression", ["Load-weighted", "Calendar-linear"])
fouling_growth = st.sidebar.selectbox("Fouling progression", ["Load-weighted", "Calendar-linear"])

with st.sidebar.expander("Filter parameters", expanded=(preset == "Custom")):
    fan_static = st.number_input("Baseline total fan static pressure (Pa)", 100.0, 3000.0, 500.0, 25.0)
    fclean = st.number_input("Clean-filter ΔP (Pa)", 0.0, 1000.0, 100.0, 10.0)
    fdirty = st.number_input("Dirty-filter ΔP at DI=1 (Pa)", fclean, 2000.0, float(p["filter_dirty_dp_pa"]), 10.0)
    fdays = st.number_input("Equivalent days to full filter degradation", 30.0, 5000.0, float(p["filter_max_days"]), 10.0)
    fexp = st.number_input("Filter nonlinearity exponent", 0.2, 5.0, 1.35, 0.05)
    airflow_loss = st.number_input("Airflow loss at DI=1 (constant-speed proxy)", 0.0, 0.50, 0.12, 0.01, format="%.2f")
    maxfanpen = st.number_input("Maximum fan-energy increase cap", 0.0, 3.0, 0.50, 0.05, format="%.2f")

with st.sidebar.expander("Fouling parameters", expanded=(preset == "Custom")):
    cdays = st.number_input("Equivalent days to full fouling", 30.0, 5000.0, float(p["fouling_max_days"]), 10.0)
    cexp = st.number_input("Fouling nonlinearity exponent", 0.2, 5.0, 1.25, 0.05)
    maxcop = st.number_input("Maximum COP loss at DI=1", 0.0, 0.80, float(p["max_cop_loss"]), 0.01, format="%.2f")
    maxcap = st.number_input("Maximum cooling-capacity loss at DI=1", 0.0, 0.80, float(p["max_capacity_loss"]), 0.01, format="%.2f")

st.sidebar.header("4. Maintenance")
strategy = st.sidebar.selectbox("Current scenario strategy", ["No maintenance", "Fixed interval", "Condition-based"], index=2)
fixed_filter = st.sidebar.number_input("Filter interval (days)", 1, 3000, 180, disabled=(strategy != "Fixed interval"))
fixed_foul = st.sidebar.number_input("Coil interval (days)", 1, 5000, 365, disabled=(strategy != "Fixed interval"))
filter_thr = st.sidebar.slider("Filter DI threshold", 0.10, 1.00, 0.85, 0.01, disabled=(strategy != "Condition-based"))
foul_thr = st.sidebar.slider("Fouling DI threshold", 0.10, 1.00, 0.80, 0.01, disabled=(strategy != "Condition-based"))
frestore = st.sidebar.slider("Filter restoration", 0.0, 1.0, 1.0, 0.05)
crestore = st.sidebar.slider("Coil restoration", 0.0, 1.0, 0.95, 0.05)

st.sidebar.header("5. Economics / carbon")
eprice = st.sidebar.number_input("Electricity price (currency/kWh)", 0.0, 1000.0, 0.0, 0.01)
fcost = st.sidebar.number_input("Filter maintenance cost/event", 0.0, 1e9, 0.0, 10.0)
ccost = st.sidebar.number_input("Coil cleaning cost/event", 0.0, 1e9, 0.0, 10.0)
ef = st.sidebar.number_input("Electricity EF (kgCO₂/kWh)", 0.0, 3.0, 0.606, 0.001, format="%.3f")
carbon_price = st.sidebar.number_input("Carbon price (currency/tCO₂)", 0.0, 1e6, 0.0, 1.0)
comfort_cost = st.sidebar.number_input("Comfort violation penalty (currency/degree-day proxy)", 0.0, 1e6, 0.0, 1.0)

with st.sidebar.expander("EMS response coefficients", expanded=False):
    sp_save = st.number_input("Cooling saving per +1°C zone setpoint", 0.0, 0.30, 0.055, 0.005, format="%.3f")
    chw_save = st.number_input("Cooling saving per +1°C CHW reset", 0.0, 0.20, 0.020, 0.005, format="%.3f")
    chw_cap = st.number_input("Capacity loss per +1°C CHW reset", 0.0, 0.20, 0.012, 0.002, format="%.3f")
    fan_exp = st.number_input("Fan static-reset power exponent", 0.5, 3.0, 1.50, 0.05)
    st.caption("These are research proxy coefficients, not measurements. Use sensitivity/uncertainty to quantify their influence if not calibrated.")

with st.sidebar.expander("Comfort proxy", expanded=False):
    comfort_enabled = st.checkbox("Enable temperature-band proxy", True)
    comfort_low = st.number_input("Lower temperature limit (°C)", 10.0, 35.0, 22.0, 0.5)
    comfort_high = st.number_input("Upper temperature limit (°C)", comfort_low, 40.0, 26.0, 0.5)
    capacity_tpen = st.number_input("Temperature penalty coefficient for capacity loss (°C)", 0.0, 10.0, 1.5, 0.1)
    airflow_tpen = st.number_input("Temperature penalty coefficient for airflow loss (°C)", 0.0, 10.0, 2.0, 0.1)

base_cfg = SimulationConfig(
    filter_mode=filter_mode,
    filter_growth=filter_growth,
    fouling_growth=fouling_growth,
    fan_total_static_pa=fan_static,
    filter_clean_dp_pa=fclean,
    filter_dirty_dp_pa=fdirty,
    filter_max_days=fdays,
    filter_exponent=fexp,
    constant_speed_airflow_loss_at_full_deg=airflow_loss,
    max_fan_energy_penalty=maxfanpen,
    fouling_max_days=cdays,
    fouling_exponent=cexp,
    max_cop_loss=maxcop,
    max_capacity_loss=maxcap,
    maintenance_strategy=strategy,
    fixed_filter_interval_days=int(fixed_filter),
    fixed_fouling_interval_days=int(fixed_foul),
    filter_maint_threshold=filter_thr,
    fouling_maint_threshold=foul_thr,
    filter_restore_fraction=frestore,
    fouling_restore_fraction=crestore,
    filter_maintenance_cost=fcost,
    fouling_maintenance_cost=ccost,
    electricity_price_per_kwh=eprice,
    electricity_ef_kg_per_kwh=ef,
    carbon_price_per_tonne=carbon_price,
    comfort_penalty_cost_per_degree_day=comfort_cost,
    zone_setpoint_cooling_saving_per_c=sp_save,
    chw_cooling_saving_per_c=chw_save,
    chw_capacity_loss_per_c=chw_cap,
    fan_static_power_exponent=fan_exp,
    comfort_proxy_enabled=comfort_enabled,
    comfort_low_c=comfort_low,
    comfort_high_c=comfort_high,
    temp_penalty_c_at_full_capacity_loss=capacity_tpen,
    airflow_temp_penalty_c_at_full_loss=airflow_tpen,
)

# --------------------------- Objective ---------------------------
st.sidebar.header("6. Optimization objective")
obj_mode = st.sidebar.selectbox("Objective mode", ["Weighted research score", "Economic objective"])
if obj_mode == "Weighted research score":
    w_energy = st.sidebar.number_input("Weight: energy", 0.0, 10.0, 0.50, 0.05)
    w_maint = st.sidebar.number_input("Weight: maintenance burden", 0.0, 10.0, 0.20, 0.05)
    w_comfort = st.sidebar.number_input("Weight: comfort", 0.0, 10.0, 0.20, 0.05)
    w_carbon = st.sidebar.number_input("Weight: carbon", 0.0, 10.0, 0.10, 0.05)
    ref_events = st.sidebar.number_input("Reference maintenance events/year", 0.1, 100.0, 6.0, 0.5)
    ref_comfort = st.sidebar.number_input("Reference comfort degree-days/day", 0.01, 20.0, 1.0, 0.1)
else:
    w_energy, w_maint, w_comfort, w_carbon, ref_events, ref_comfort = 0.5, 0.2, 0.2, 0.1, 6.0, 1.0
    if eprice == 0 and fcost == 0 and ccost == 0 and carbon_price == 0 and comfort_cost == 0:
        st.sidebar.warning("Economic objective is all zero. Enter at least one price/cost/penalty.")

obj_cfg = ObjectiveConfig(
    mode=obj_mode,
    weight_energy=w_energy,
    weight_maintenance=w_maint,
    weight_comfort=w_comfort,
    weight_carbon=w_carbon,
    reference_maintenance_events_per_year=ref_events,
    reference_comfort_degree_days_per_day=ref_comfort,
)

# --------------------------- Helper UI ---------------------------
def assumptions_table(cfg: SimulationConfig) -> pd.DataFrame:
    items = [
        ("Healthy baseline", "Uploaded DesignBuilder data", "Reference data; never overwritten"),
        ("Filter dirty ΔP", cfg.filter_dirty_dp_pa, "Assumed/literature/manufacturer range until calibrated"),
        ("Filter full-degradation days", cfg.filter_max_days, "Scenario parameter"),
        ("Maximum fouling COP loss", cfg.max_cop_loss, "Scenario parameter"),
        ("Maximum fouling capacity loss", cfg.max_capacity_loss, "Scenario parameter"),
        ("Fouling full-degradation days", cfg.fouling_max_days, "Scenario parameter"),
        ("Maintenance strategy", cfg.maintenance_strategy, "Decision rule"),
        ("EMS cooling response / setpoint", cfg.zone_setpoint_cooling_saving_per_c, "Editable proxy coefficient"),
        ("EMS cooling response / CHW", cfg.chw_cooling_saving_per_c, "Editable proxy coefficient"),
        ("CHW reset capacity coefficient", cfg.chw_capacity_loss_per_c, "Editable proxy coefficient"),
        ("Fan static power exponent", cfg.fan_static_power_exponent, "Editable proxy coefficient"),
        ("Comfort model", "Temperature-band proxy" if cfg.comfort_proxy_enabled else "Disabled", "Not PMV/PPD unless externally calibrated"),
    ]
    return pd.DataFrame(items, columns=["Item", "Value", "Interpretation"])


def make_progress(label):
    box = st.empty()
    bar = st.progress(0.0)

    def update(i, total):
        frac = min(max(i / max(total, 1), 0.0), 1.0)
        bar.progress(frac)
        box.caption(f"{label}: {i}/{total}")

    return box, bar, update


def range_editor(prefix, defaults):
    ranges = {}
    modes = {}
    labels = {
        "filter_dirty_dp_pa": "Dirty filter ΔP (Pa)",
        "filter_max_days": "Filter full-degradation days",
        "filter_exponent": "Filter exponent",
        "fouling_max_days": "Fouling full-degradation days",
        "max_cop_loss": "Maximum COP loss",
        "max_capacity_loss": "Maximum capacity loss",
    }
    for key, (lo0, hi0) in defaults.items():
        c1, c2, c3 = st.columns([2.1, 1, 1])
        c1.write(labels.get(key, key))
        lo = c2.number_input("Min", value=float(lo0), key=f"{prefix}_{key}_lo", label_visibility="collapsed")
        hi = c3.number_input("Max", value=float(hi0), key=f"{prefix}_{key}_hi", label_visibility="collapsed")
        if hi < lo:
            lo, hi = hi, lo
        ranges[key] = (float(lo), float(hi))
        current = float(getattr(base_cfg, key))
        modes[key] = float(np.clip(current, lo, hi))
    return ranges, modes


# --------------------------- Tabs ---------------------------
tabs = st.tabs([
    "Data & baseline",
    "Scenario simulator",
    "Sensitivity",
    "Uncertainty",
    "Maintenance optimizer",
    "EMS + maintenance optimizer",
    "Methodology & exports",
])

with tabs[0]:
    st.subheader("Healthy baseline inspection")
    kpi = baseline_kpis(df, mapping)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Rows", f"{kpi['rows']:,}")
    c2.metric("Cooling electricity", f"{kpi['cooling_kwh']/1000:,.1f} MWh")
    c3.metric("Fan electricity", f"{kpi['fan_kwh']/1000:,.1f} MWh")
    c4.metric("Cooling + fan", f"{kpi['cooling_fan_kwh']/1000:,.1f} MWh")
    c5.metric("Seasonal COP", "N/A" if not np.isfinite(kpi["seasonal_cop"]) else f"{kpi['seasonal_cop']:.3f}")
    st.write(f"**Date range:** {kpi['date_min'].date()} → {kpi['date_max'].date()}")

    detected = pd.DataFrame({"Role": list(mapping.keys()), "Detected / mapped column": list(mapping.values())})
    st.dataframe(detected, use_container_width=True, hide_index=True)
    with st.expander("Cleaned data preview"):
        st.dataframe(df.head(300), use_container_width=True, hide_index=True)

with tabs[1]:
    st.subheader("Single degradation + maintenance scenario")
    st.write("This tab is your controlled experiment before running automated analyses.")
    try:
        scenario_result, scenario_summary = simulate(df, mapping, base_cfg)
        score = calculate_objective(scenario_summary, obj_cfg)
    except Exception as e:
        st.error(f"Simulation error: {e}")
        st.stop()

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Original healthy HVAC", f"{scenario_summary['original_healthy_hvac_kwh']/1000:,.1f} MWh")
    c2.metric("Degraded scenario HVAC", f"{scenario_summary['degraded_ems_hvac_kwh']/1000:,.1f} MWh")
    c3.metric("Degradation penalty", f"{scenario_summary['degradation_penalty_kwh']/1000:,.1f} MWh")
    c4.metric("Filter events", scenario_summary["filter_events"])
    c5.metric("Coil events", scenario_summary["fouling_events"])
    c6.metric("Objective", f"{score:,.4f}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original COP", "N/A" if not np.isfinite(scenario_summary["original_seasonal_cop"]) else f"{scenario_summary['original_seasonal_cop']:.3f}")
    c2.metric("Degraded COP", "N/A" if not np.isfinite(scenario_summary["degraded_ems_seasonal_cop"]) else f"{scenario_summary['degraded_ems_seasonal_cop']:.3f}")
    c3.metric("Net saving vs original", f"{scenario_summary['net_hvac_saving_vs_original_kwh']/1000:,.1f} MWh")
    c4.metric("Comfort degree-days", f"{scenario_summary['comfort_degree_days']:,.1f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Degradation indices**")
        st.line_chart(scenario_result.set_index("Date/Time")[["Filter Degradation Index", "Fouling Degradation Index"]])
    with right:
        st.markdown("**Daily energy penalty relative to EMS-healthy baseline**")
        st.line_chart(
            scenario_result.set_index("Date/Time")[[
                "Filter Degradation Penalty vs EMS Healthy (kWh)",
                "Fouling Degradation Penalty vs EMS Healthy (kWh)",
            ]]
        )

    annual = annual_summary(scenario_result)
    st.markdown("**Annual comparison**")
    st.dataframe(annual, use_container_width=True, hide_index=True)

    xlsx = build_excel_bytes(scenario_result, scenario_summary, annual, assumptions_table(base_cfg))
    c1, c2 = st.columns(2)
    c1.download_button(
        "Download scenario CSV",
        scenario_result.to_csv(index=False).encode("utf-8-sig"),
        "V2_scenario_daily_results.csv",
        "text/csv",
        use_container_width=True,
    )
    c2.download_button(
        "Download scenario Excel",
        xlsx,
        "V2_scenario_results.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

with tabs[2]:
    st.subheader("Automatic global sensitivity analysis")
    st.write(
        "Sweep many filter/fouling combinations automatically. The platform reports global Spearman rank sensitivity, so you can identify which assumed degradation parameters most strongly control energy, COP, maintenance, and comfort outputs."
    )
    method = st.selectbox("Sampling design", ["Latin Hypercube", "Monte Carlo"], index=0, key="sens_method")
    n_runs = st.number_input("Number of sensitivity runs", 20, 5000, 300, 20, key="sens_n")
    seed = st.number_input("Random seed", 0, 10_000_000, 42, 1, key="sens_seed")
    st.markdown("**Parameter ranges**")
    sens_ranges, sens_modes = range_editor("sens", DEFAULT_PARAMETER_RANGES)

    if st.button("Run sensitivity analysis", type="primary", key="run_sens"):
        samples = sample_parameter_space(sens_ranges, int(n_runs), method=method, seed=int(seed))
        box, bar, callback = make_progress("Sensitivity simulations")
        runs = run_samples(df, mapping, base_cfg, samples, obj_cfg, callback)
        bar.empty(); box.empty()
        outputs = [
            "degradation_penalty_kwh",
            "degraded_ems_seasonal_cop",
            "maintenance_events_total",
            "comfort_degree_days",
            "total_operating_cost",
            "objective",
        ]
        sens = spearman_sensitivity(runs, sens_ranges.keys(), outputs)
        st.session_state["sens_runs"] = runs
        st.session_state["sens_table"] = sens

    if "sens_runs" in st.session_state:
        runs = st.session_state["sens_runs"]
        sens = st.session_state["sens_table"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Runs completed", len(runs))
        c2.metric("Penalty range", f"{runs['degradation_penalty_kwh'].min()/1000:,.1f}–{runs['degradation_penalty_kwh'].max()/1000:,.1f} MWh")
        c3.metric("COP range", f"{runs['degraded_ems_seasonal_cop'].min():.3f}–{runs['degraded_ems_seasonal_cop'].max():.3f}")

        out_choice = st.selectbox("Sensitivity output", sorted(sens["Output"].dropna().unique()), key="sens_output")
        chart = sens[sens["Output"] == out_choice].sort_values("Absolute sensitivity", ascending=False).set_index("Parameter")[["Absolute sensitivity"]]
        st.bar_chart(chart)
        st.dataframe(sens, use_container_width=True, hide_index=True)
        st.download_button("Download sensitivity runs CSV", runs.to_csv(index=False).encode("utf-8-sig"), "V2_sensitivity_runs.csv", "text/csv")

with tabs[3]:
    st.subheader("Uncertainty analysis — Monte Carlo / Latin Hypercube")
    st.write(
        "Use this when degradation parameters are uncertain. Results are reported as P05/P50/P95 and other statistics instead of one deterministic answer."
    )
    umethod = st.selectbox("Sampling method", ["Latin Hypercube", "Monte Carlo"], index=0, key="unc_method")
    distribution = st.selectbox("Parameter distribution", ["Uniform", "Triangular"], index=1, key="unc_dist")
    un = st.number_input("Number of uncertainty simulations", 20, 10000, 500, 50, key="unc_n")
    useed = st.number_input("Random seed", 0, 10_000_000, 123, 1, key="unc_seed")
    st.markdown("**Uncertain parameter bounds**")
    unc_ranges, unc_modes = range_editor("unc", DEFAULT_PARAMETER_RANGES)
    if distribution == "Triangular":
        st.caption("Triangular mode is the current scenario value, clipped to each selected range.")

    if st.button("Run uncertainty analysis", type="primary", key="run_unc"):
        samples = sample_parameter_space(
            unc_ranges,
            int(un),
            method=umethod,
            seed=int(useed),
            distribution=distribution,
            modes=unc_modes,
        )
        box, bar, callback = make_progress("Uncertainty simulations")
        runs = run_samples(df, mapping, base_cfg, samples, obj_cfg, callback)
        bar.empty(); box.empty()
        outputs = [
            "degradation_penalty_kwh",
            "degraded_ems_hvac_kwh",
            "degraded_ems_seasonal_cop",
            "maintenance_events_total",
            "comfort_degree_days",
            "total_co2_kg",
            "total_operating_cost",
            "objective",
        ]
        pct = uncertainty_percentiles(runs, outputs)
        st.session_state["unc_runs"] = runs
        st.session_state["unc_pct"] = pct

    if "unc_runs" in st.session_state:
        runs = st.session_state["unc_runs"]
        pct = st.session_state["unc_pct"]
        st.dataframe(pct, use_container_width=True, hide_index=True)
        metric = st.selectbox("View sampled output", [c for c in ["degradation_penalty_kwh", "degraded_ems_seasonal_cop", "total_operating_cost", "comfort_degree_days"] if c in runs], key="unc_metric")
        hist = pd.DataFrame({metric: pd.to_numeric(runs[metric], errors="coerce").dropna()})
        # Ordered values give a robust visual without extra plotting dependencies.
        st.line_chart(hist.sort_values(metric).reset_index(drop=True))
        st.download_button("Download uncertainty runs CSV", runs.to_csv(index=False).encode("utf-8-sig"), "V2_uncertainty_runs.csv", "text/csv")

with tabs[4]:
    st.subheader("Condition-based maintenance threshold optimizer")
    st.write("This grid search determines the filter replacement and coil-cleaning thresholds instead of assuming 0.80/0.85.")
    c1, c2, c3 = st.columns(3)
    fmin = c1.number_input("Filter threshold min", 0.10, 0.99, 0.40, 0.05)
    fmax = c1.number_input("Filter threshold max", fmin, 1.00, 0.95, 0.05)
    cmin = c2.number_input("Fouling threshold min", 0.10, 0.99, 0.40, 0.05)
    cmax = c2.number_input("Fouling threshold max", cmin, 1.00, 0.95, 0.05)
    step = c3.number_input("Threshold step", 0.01, 0.25, 0.05, 0.01)
    fvals = np.round(np.arange(fmin, fmax + step / 2, step), 4)
    cvals = np.round(np.arange(cmin, cmax + step / 2, step), 4)
    st.caption(f"Grid size: {len(fvals)} × {len(cvals)} = {len(fvals)*len(cvals):,} simulations")

    if st.button("Optimize maintenance thresholds", type="primary", key="run_maint"):
        box, bar, callback = make_progress("Maintenance optimization")
        table, best = optimize_maintenance_thresholds(df, mapping, base_cfg, obj_cfg, fvals, cvals, callback)
        bar.empty(); box.empty()
        st.session_state["maint_table"] = table
        st.session_state["maint_best"] = best

    if "maint_table" in st.session_state:
        table = st.session_state["maint_table"]
        best = st.session_state["maint_best"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Optimal filter threshold", f"{best['Filter threshold']:.3f}")
        c2.metric("Optimal fouling threshold", f"{best['Fouling threshold']:.3f}")
        c3.metric("Objective", f"{best['Objective']:.5f}")
        c4.metric("Events/year", f"{best['maintenance_events_per_year']:.2f}")
        top = table.head(30)[["Filter threshold", "Fouling threshold", "Objective", "degraded_ems_hvac_kwh", "maintenance_events_total", "comfort_degree_days"]]
        st.dataframe(top, use_container_width=True, hide_index=True)
        pivot = table.pivot(index="Filter threshold", columns="Fouling threshold", values="Objective")
        st.markdown("**Objective landscape**")
        st.dataframe(pivot.style.format("{:.4f}"), use_container_width=True)
        st.download_button("Download maintenance optimization CSV", table.to_csv(index=False).encode("utf-8-sig"), "V2_maintenance_optimizer.csv", "text/csv")

with tabs[5]:
    st.subheader("Joint degradation-aware EMS + maintenance optimization")
    st.write(
        "The optimizer simultaneously searches operating controls and condition-based maintenance thresholds. The algorithm is an Iterative Elite Stochastic Search: reproducible random exploration, elite retention, and progressively focused sampling."
    )
    st.warning(
        "EMS savings/capacity responses are proxy models because the uploaded DesignBuilder dataset does not contain re-simulated control-response experiments. Keep the coefficients visible and include them in sensitivity/uncertainty studies."
    )

    bounds0 = default_ems_bounds()
    bounds = {}
    labels = {
        "zone_setpoint_offset_c": "Zone setpoint offset (°C)",
        "chw_reset_c": "CHW supply reset (°C)",
        "fan_static_pressure_ratio": "Fan static-pressure ratio",
        "filter_maint_threshold": "Filter maintenance threshold",
        "fouling_maint_threshold": "Fouling maintenance threshold",
    }
    st.markdown("**Decision-variable bounds**")
    for key, (lo0, hi0) in bounds0.items():
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.write(labels[key])
        lo = c2.number_input("Lower", value=float(lo0), key=f"ems_{key}_lo", label_visibility="collapsed")
        hi = c3.number_input("Upper", value=float(hi0), key=f"ems_{key}_hi", label_visibility="collapsed")
        bounds[key] = (min(lo, hi), max(lo, hi))

    c1, c2, c3, c4 = st.columns(4)
    pop = c1.number_input("Population", 8, 300, 40, 4)
    gens = c2.number_input("Generations", 1, 100, 10, 1)
    elite = c3.number_input("Elite fraction", 0.05, 0.80, 0.20, 0.05)
    oseed = c4.number_input("Seed", 0, 10_000_000, 42, 1)
    st.caption(f"Planned evaluations: {int(pop)*int(gens):,}")

    if st.button("Run joint EMS + maintenance optimization", type="primary", key="run_joint"):
        box, bar, callback = make_progress("Joint optimization")
        allruns, hist, best = iterative_elite_stochastic_search(
            df,
            mapping,
            base_cfg,
            obj_cfg,
            bounds,
            population=int(pop),
            generations=int(gens),
            elite_fraction=float(elite),
            seed=int(oseed),
            progress=callback,
        )
        bar.empty(); box.empty()
        st.session_state["joint_runs"] = allruns
        st.session_state["joint_hist"] = hist
        st.session_state["joint_best"] = best

    if "joint_runs" in st.session_state:
        allruns = st.session_state["joint_runs"]
        hist = st.session_state["joint_hist"]
        best = st.session_state["joint_best"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Setpoint offset", f"{best['zone_setpoint_offset_c']:.2f} °C")
        c2.metric("CHW reset", f"{best['chw_reset_c']:.2f} °C")
        c3.metric("Fan static ratio", f"{best['fan_static_pressure_ratio']:.3f}")
        c4.metric("Filter threshold", f"{best['filter_maint_threshold']:.3f}")
        c5.metric("Fouling threshold", f"{best['fouling_maint_threshold']:.3f}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Best objective", f"{best['Objective']:.5f}")
        c2.metric("HVAC saving vs original", f"{best['net_hvac_saving_vs_original_kwh']/1000:,.1f} MWh")
        c3.metric("Events/year", f"{best['maintenance_events_per_year']:.2f}")
        c4.metric("Comfort degree-days", f"{best['comfort_degree_days']:,.1f}")

        st.markdown("**Optimization convergence**")
        st.line_chart(hist.set_index("Generation")[["Best Objective", "Median Objective"]])
        st.markdown("**Best 25 candidate solutions**")
        showcols = [
            "Objective", "zone_setpoint_offset_c", "chw_reset_c", "fan_static_pressure_ratio",
            "filter_maint_threshold", "fouling_maint_threshold", "degraded_ems_hvac_kwh",
            "net_hvac_saving_vs_original_kwh", "maintenance_events_per_year", "comfort_degree_days",
            "degraded_ems_seasonal_cop",
        ]
        st.dataframe(allruns[showcols].head(25), use_container_width=True, hide_index=True)
        st.download_button("Download all optimizer candidates CSV", allruns.to_csv(index=False).encode("utf-8-sig"), "V2_joint_EMS_maintenance_optimizer.csv", "text/csv")

with tabs[6]:
    st.subheader("Methodology, defendability, and combined export")
    st.dataframe(assumptions_table(base_cfg), use_container_width=True, hide_index=True)

    st.markdown(
        """
### Core interpretation
- **Healthy DesignBuilder values:** reference observations from the simulation export.
- **Filter clogging:** simulated through degradation index → filter pressure drop → fan/airflow response.
- **Fouling:** simulated through degradation index → COP ratio and cooling-capacity ratio.
- **Sensitivity:** global rank correlation across many sampled parameter combinations.
- **Uncertainty:** Monte Carlo or Latin Hypercube propagation of uncertain input ranges into output intervals.
- **Maintenance optimizer:** exhaustive threshold grid search under the chosen objective.
- **EMS optimizer:** joint stochastic search over setpoint reset, CHW reset, fan static reset, and maintenance thresholds.

### Important thesis statement
When degradation measurements are unavailable, results are **scenario-based / uncertainty-bounded predictions**, not field identification of actual equipment condition.
"""
    )

    # Build a compact combined workbook if a scenario exists (always available in this app run).
    scenario_result, scenario_summary = simulate(df, mapping, base_cfg)
    extras = {}
    for key, name in [
        ("sens_runs", "Sensitivity Runs"),
        ("sens_table", "Sensitivity Ranking"),
        ("unc_runs", "Uncertainty Runs"),
        ("unc_pct", "Uncertainty Percentiles"),
        ("maint_table", "Maintenance Optimization"),
        ("joint_runs", "Joint Optimization"),
        ("joint_hist", "Optimizer History"),
    ]:
        if key in st.session_state:
            extras[name] = st.session_state[key]
    workbook = build_excel_bytes(
        scenario_result,
        scenario_summary,
        annual_summary(scenario_result),
        assumptions_table(base_cfg),
        extras,
    )
    st.download_button(
        "Download combined research workbook",
        workbook,
        "HVAC_Degradation_EMS_V2_complete_results.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

st.caption("V2 local research prototype. No scikit-learn or SciPy is required by the app. Reproducible sampling and optimization use NumPy seeds.")
