import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from pathlib import Path
import matplotlib.pyplot as plt
root = Path(__file__).resolve().parent
out = root / 'results'
for folder in (out, root / 'data', root / 'figures'):
    folder.mkdir(exist_ok=True)
rng = np.random.default_rng(42)
time = pd.date_range('2026-01-01', periods=90 * 288, freq='5min')
hour = time.hour + time.minute / 60
profile = np.select([hour < 6, hour < 9, hour < 12, hour < 18, hour < 22], [110, 150, 170, 180, 200], default=130)
rho = np.clip((profile - 100) / 100 * np.where(time.dayofweek >= 5, 0.85, 1) + rng.normal(0, 0.05, len(time)), 0, 1)
df = pd.DataFrame({'timestamp': time, 'prb_load': rho, 'lte_power': 100 + 100 * rho})
df.to_csv(root / 'data' / 'synthetic.csv', index=False)
for name, v in [('hour', hour / 24), ('day', time.dayofweek / 7)]:
    df[name + '_sin'] = np.sin(2 * np.pi * v)
    df[name + '_cos'] = np.cos(2 * np.pi * v)
for lag in [1, 3, 12, 288, 2016]:
    df[f'lag_{lag}'] = df.lte_power.shift(lag)
df['mean_12'] = df.lte_power.rolling(12).mean()
df['std_12'] = df.lte_power.rolling(12).std()
df['mean_288'] = df.lte_power.rolling(288).mean()
H = 288
X = df.drop(columns='timestamp')
y = pd.concat([df.lte_power.shift(-h) for h in range(1, H + 1)], axis=1)
idx = np.arange(2016, len(df) - H)
split = int(len(idx) * 0.8)
train = idx[:split - H]
test = idx[split:]
model = make_pipeline(StandardScaler(), LinearRegression()).fit(X.iloc[train], y.iloc[train])
pred = np.clip(model.predict(X.iloc[test]), 100, 200)
metrics = []
for h in [12, 288]:
    e = pred[:, :h] - y.iloc[test, :h].to_numpy()
    z = y.iloc[test, :h].to_numpy()
    metrics.append([h // 12, np.abs(e).mean(), np.sqrt((e ** 2).mean()), 100 * np.mean(abs(e) / z), 1 - (e ** 2).sum() / ((z - z.mean()) ** 2).sum()])
scores = pd.DataFrame(metrics, columns=['hours', 'MAE', 'RMSE', 'MAPE', 'R2'])
scores.to_csv(out / 'experiment_3_4_metrics.csv', index=False)
print(scores)
start = next((i for i in test if i - 1 >= test[0] and time[i].hour == 0 and (time[i].minute == 0) and (time[i].dayofweek < 5) and (i + 287 <= test[-1])))
print('date', time[start])
demand = df.lte_power.iloc[start:start + 288].to_numpy()
print('demand', demand.sum() / 12)
rows = []
traces = []
for initial in [100, 80, 70]:
    for mode in ['baseline', 'threshold', 'predictive']:
        soc = initial
        served = 0
        curtailed = 0
        active = 0
        limited = 0
        for k, p in enumerate(demand):
            energy = max(0, (soc - 10) / 100 * 5120 * 0.95)
            remaining = (288 - k) / 12
            limit = 200
            if mode == 'threshold' and soc <= 30:
                limit = 100
            if mode == 'predictive':
                forecast = pred[start + k - 1 - test[0], :288 - k]
                required = (forecast + 10).sum() / 12
                if required > energy:
                    limit = np.clip(energy / remaining - 10, 100, 200)
            actual = min(p, limit)
            duration = min(1 / 12, energy / (actual + 10)) if energy > 1e-08 else 0
            active += duration
            served += actual * duration
            curtailed += (p - actual) * duration
            limited += duration if actual < p - 1e-08 else 0
            soc = max(10, soc - 100 * (actual + 10) * duration / (5120 * 0.95))
            traces.append([initial, mode, k / 12, p, actual if duration else 0, soc, duration, limit])
        rows.append([initial, mode, active, soc, served, curtailed, limited, demand.sum() / 12 - served])
r = pd.DataFrame(rows, columns=['initial_soc', 'mode', 'runtime_h', 'final_soc', 'lte_energy_Wh', 'curtailed_Wh', 'limited_h', 'unserved_Wh'])
r.to_csv(out / 'experiment_results.csv', index=False)
t = pd.DataFrame(traces, columns=['initial_soc', 'mode', 'hour', 'requested_W', 'actual_W', 'soc_end', 'active_h', 'limit_W'])
t.to_csv(out / 'experiment_timeseries.csv', index=False)
from charts import overview, scenarios, sensitivity
overview(r, t, scores, root / 'figures')
rows = []
for T in [4, 8, 12, 16, 20, 24]:
    for initial in range(30, 101, 10):
        for mode in ['baseline', 'threshold', 'predictive']:
            soc = initial
            active = served = limited = 0.0
            N = T * 12
            for k, p in enumerate(demand[:N]):
                energy = max(0, (soc - 10) / 100 * 5120 * 0.95)
                remaining = (N - k) / 12
                limit = 200
                if mode == 'threshold' and soc <= 30:
                    limit = 100
                if mode == 'predictive' and (pred[start + k - 1 - test[0], :N - k] + 10).sum() / 12 > energy:
                    limit = np.clip(energy / remaining - 10, 100, 200)
                actual = min(p, limit)
                duration = min(1 / 12, energy / (actual + 10)) if energy > 1e-08 else 0
                active += duration
                served += actual * duration
                limited += duration if actual < p - 1e-08 else 0
                soc = max(10, soc - 100 * (actual + 10) * duration / (5120 * 0.95))
            rows.append([T, initial, mode, active, soc, served, 100 * served / (demand[:N].sum() / 12), limited, active >= T - 1e-07])
r = pd.DataFrame(rows, columns=['outage_h', 'initial_soc', 'mode', 'runtime_h', 'final_soc', 'lte_energy_Wh', 'served_pct', 'limited_h', 'success'])
r.to_csv(out / 'experiment_3_2_results.csv', index=False)
print(r.groupby('mode').success.sum())
scenarios(r, root / 'figures')

def simulate(initial, soh=100, bias=0, T=24, expected=24):
    soc = initial
    active = served = limited = 0.0
    N = T * 12
    cap = 5120 * soh / 100 * 0.95
    for k, p in enumerate(demand[:N]):
        energy = max(0, (soc - 10) / 100 * cap)
        remaining = max(1, expected * 12 - k)
        limit = 200
        forecast = np.clip(pred[start + k - 1 - test[0], :remaining] * (1 + bias / 100), 100, 200)
        if (forecast + 10).sum() / 12 > energy:
            limit = np.clip(energy / (remaining / 12) - 10, 100, 200)
        actual = min(p, limit)
        duration = min(1 / 12, energy / (actual + 10)) if energy > 1e-08 else 0
        active += duration
        served += actual * duration
        limited += duration if actual < p - 1e-08 else 0
        soc = max(10, soc - 100 * (actual + 10) * duration / cap)
    return [active, soc, served, 100 * served / (demand[:N].sum() / 12), limited, active >= T - 1e-07]
rows = []
for s in [70, 80]:
    for b in range(-30, 31, 10):
        rows.append(['bias', s, 100, b, 24, 24, *simulate(s, bias=b)])
    for h in range(60, 101, 10):
        rows.append(['soh', s, h, 0, 24, 24, *simulate(s, soh=h)])
    for t in [16, 18, 20, 22, 24]:
        rows.append(['duration', s, 100, 0, t, 20, *simulate(s, T=t, expected=20)])
r = pd.DataFrame(rows, columns=['factor', 'initial_soc', 'soh', 'bias', 'actual_h', 'expected_h', 'runtime_h', 'final_soc', 'lte_energy_Wh', 'served_pct', 'limited_h', 'success'])
r.to_csv(out / 'experiment_3_3_results.csv', index=False)
sensitivity(r, root / 'figures')
