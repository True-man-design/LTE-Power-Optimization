# LTE power optimization

A reproducible simulation of a battery-backed LTE station. The controller estimates the energy needed until grid power returns and limits LTE power when the forecast exceeds the usable battery energy.

![Successful cases by control strategy](figures/fig_3_17.png)

## Reproduce the study

Use Python 3.12 in a fresh virtual environment. Run these commands from the project root.

```sh
python -m pip install -r requirements.txt
python main.py
python verify.py
```

The run replaces generated CSV files and figures. No external data or credentials are needed.

| Section | Experiment | Output in results/ |
|---|---|---|
| 3.1 | 24 h outage, three initial charge levels and three policies | experiment_results.csv and experiment_timeseries.csv |
| 3.2 | 4–24 h outages, 30–100% initial SOC | experiment_3_2_results.csv |
| 3.3 | Forecast bias, battery health and delayed restoration | experiment_3_3_results.csv |
| 3.4 | Linear regression over the first 12 and all 288 forecast steps | experiment_3_4_metrics.csv |

## Method and limits

The generator uses seed 42 and produces 90 days of synthetic demand at five-minute intervals in data/synthetic.csv. The model uses calendar features, current demand, lags and rolling statistics. The chronological 80/20 split includes a 288-step gap. Forecasts are clipped to 100–200 W. Metrics pool all forecast origins and steps in each window.

Control experiments reuse the synthetic demand of 16 March 2026 starting at midnight. The controller observes requested demand even when actual power is limited. Battery capacity is 5120 Wh at full health, with 95% discharge efficiency, a 10% SOC floor and 10 W auxiliary load. Threshold control caps LTE power at 100 W from 30% SOC. Predictive control recalculates the cap every five minutes. After an expected outage expires it uses a single remaining step.

The three strategies sustained power in 29, 36 and 38 of 48 cases respectively. These counts describe a fixed scenario grid, not field reliability. Runtime stops at restoration. The served percentage measures energy delivered relative to requested LTE energy. It does not measure radio service quality. No hardware was tested.
