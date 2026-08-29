# HVAC Degradation + EMS Optimization Platform V2

A local Streamlit research application for studying **Energy Management in Air-Conditioning Systems under Equipment Degradation and Maintenance** when the available DesignBuilder dataset represents a healthy/reference system.

## Main V2 capabilities

1. **Healthy DesignBuilder baseline import**
   - Single `ALL DATA.csv` or multiple CSV exports.
   - Encoding robustness, unit-row removal, summary-row removal, date parsing, date-based merging.

2. **Filter-clogging simulation**
   - Dimensionless filter degradation index.
   - Nonlinear clean-to-dirty filter pressure drop.
   - VFD/constant-airflow mode or constant-speed/airflow-loss proxy.
   - Load-weighted or calendar-linear accumulation.

3. **Fouling simulation**
   - Dimensionless fouling index.
   - COP degradation and cooling-capacity degradation modeled separately.
   - Load-weighted or calendar-linear accumulation.

4. **Automatic global sensitivity analysis**
   - Hundreds or thousands of simulations.
   - Latin Hypercube Sampling or Monte Carlo.
   - Spearman rank sensitivity for energy, COP, maintenance, comfort, cost, and objective.

5. **Uncertainty analysis**
   - Monte Carlo or Latin Hypercube.
   - Uniform or triangular uncertain parameters.
   - P05/P25/P50/P75/P95 output intervals.

6. **Maintenance-threshold optimizer**
   - Exhaustive condition-based grid search.
   - Optimizes filter replacement and fouling-cleaning thresholds.
   - Economic or weighted research objective.

7. **Joint degradation-aware EMS + maintenance optimization**
   - Iterative Elite Stochastic Search.
   - Simultaneous decision variables:
     - zone-temperature setpoint offset,
     - chilled-water supply reset,
     - fan static-pressure reset ratio,
     - filter maintenance threshold,
     - fouling maintenance threshold.
   - Reproducible random seed and convergence history.

8. **Research exports**
   - Daily scenario CSV.
   - Scenario Excel workbook.
   - Sensitivity/uncertainty/optimizer CSVs.
   - Combined Excel research workbook.

## Scientific limitation

The program does **not** claim to identify real filter or coil degradation from DesignBuilder baseline files when field degradation measurements are absent. Filter pressure drop, degradation rates, COP loss, capacity loss, and EMS response coefficients are simulation assumptions. They should be justified with literature/manufacturer ranges and propagated through sensitivity and uncertainty analysis.

The EMS layer is also a transparent **proxy response model** unless control-response coefficients are calibrated from additional DesignBuilder/EnergyPlus parametric runs or field data.

## Recommended local installation

Use Python 3.11 64-bit and an isolated virtual environment.

### One-click Windows

Run `install_and_run.bat`.

### Manual

```text
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python -m streamlit run app.py
```

## Runtime dependencies

Only Streamlit, pandas, NumPy, and openpyxl are required. The analysis algorithms do not require scikit-learn or SciPy.
