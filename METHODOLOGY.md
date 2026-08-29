# Methodology — V2

## 1. Healthy reference

Uploaded DesignBuilder time-series data are treated as the healthy/reference system. They are never overwritten. Every degraded/controlled scenario is derived from those baseline values.

## 2. Filter clogging

A filter degradation state `Df` evolves from 0 (clean) to 1 (defined dirty condition). The filter pressure drop is:

`ΔPf = ΔPclean + (ΔPdirty - ΔPclean) * Df^nf`

For a VFD/constant-airflow scenario, fan energy is increased in proportion to the simulated increase in total static pressure, with a user-defined cap. For a constant-speed proxy, airflow falls with degradation and fan power follows a bounded fan-law proxy.

## 3. Fouling

A fouling state `Dc` evolves from 0 to 1. Fouling affects COP and capacity separately:

`COP_ratio = 1 - Lcop * Dc^nc`

`Capacity_ratio = 1 - Lcap * Dc^nc`

Cooling electricity is then adjusted relative to the healthy/EMS baseline by the reciprocal COP ratio.

## 4. Degradation accumulation

Calendar-linear mode applies a constant daily increment. Load-weighted mode multiplies daily degradation accumulation by normalized fan or cooling-load intensity, with a small aging floor.

## 5. Maintenance

Three scenario strategies are supported: no maintenance, fixed interval, and condition-based maintenance. Maintenance partially or fully restores the relevant degradation state.

The threshold optimizer performs an exhaustive grid search over filter and fouling thresholds and minimizes the selected objective.

## 6. EMS proxy

Because one healthy DesignBuilder export does not contain the response of energy use to alternative control setpoints, V2 uses explicit editable coefficients:

- cooling saving per +1°C zone setpoint offset,
- cooling saving per +1°C chilled-water reset,
- capacity penalty per +1°C chilled-water reset,
- fan-energy response to fan static-pressure reset.

These are **not measured coefficients** unless independently calibrated. They are intentionally exposed for sensitivity and uncertainty analysis.

## 7. Sensitivity

The platform samples uncertain degradation parameters using Latin Hypercube Sampling or Monte Carlo and calculates Spearman rank correlations between each input and important outputs. Absolute rank correlation is used as a transparent global sensitivity indicator.

## 8. Uncertainty

Uniform or triangular input distributions are propagated through the full multi-year simulation. Output uncertainty is summarized with mean, standard deviation, minimum, maximum, and P05/P25/P50/P75/P95.

## 9. Optimization objective

### Economic objective

The program minimizes total modeled operating cost:

`energy cost + maintenance cost + carbon cost + comfort-violation cost`

### Weighted research objective

When reliable economic inputs are not available, the optimizer uses a dimensionless weighted score combining:

- degraded HVAC energy relative to the healthy baseline,
- maintenance events per year,
- temperature-band violation proxy,
- carbon emissions relative to the healthy baseline.

All weights and normalization references are user editable.

## 10. Joint degradation-aware EMS optimization

The Iterative Elite Stochastic Search simultaneously optimizes:

- zone setpoint offset,
- chilled-water reset,
- fan static-pressure ratio,
- filter maintenance threshold,
- fouling maintenance threshold.

At each generation the best candidates are retained and the next population concentrates around the elite region while preserving random global exploration. A fixed seed makes the optimization repeatable.

## 11. Interpretation

Without physical degradation measurements, V2 produces scenario-based and uncertainty-bounded degradation impacts. It should be described as simulation/virtual experimentation rather than field diagnosis.
