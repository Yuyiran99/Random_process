# -*- coding: utf-8 -*-
"""Q1: plot one test window comparing actual power with SeasonalNaive & AutoRidge."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = ROOT / "packages" / "energy-expert"
if not EXP.exists():
    EXP = ROOT / "Wanxiang" / "packages" / "energy-expert"
OUT = HERE / "结果"
OUT.mkdir(parents=True, exist_ok=True)

fc = pd.read_csv(EXP / "outputs" / "pvod_models" / "test_comparison_forecasts.csv",
                 parse_dates=["ds", "origin"])
origin = pd.Timestamp("2019-05-24 17:30:00")
win = fc[(fc.origin == origin) & (fc.model.isin(["SeasonalNaive", "AutoRidge"]))]
truth = win[win.model == "AutoRidge"].sort_values("ds")[["ds", "y"]]

# observed history from raw station00 data
raw = pd.read_csv(EXP / "dataset" / "PVOD" / "station00.csv", parse_dates=["date_time"])
hist = raw[(raw.date_time >= origin - pd.Timedelta(hours=30)) & (raw.date_time <= origin)][["date_time", "power"]]
hist.columns = ["ds", "y"]

fig, ax = plt.subplots(figsize=(11, 4.6))
ax.plot(hist.ds, hist.y, color="0.35", lw=1.4, label="Observed history")
ax.plot(truth.ds, truth.y, color="black", ls="--", lw=1.8, label="Actual (future)")
for name, color in [("SeasonalNaive", "#e07b39"), ("AutoRidge", "#1f77b4")]:
    g = win[win.model == name].sort_values("ds")
    ax.plot(g.ds, g.y_pred, color=color, lw=1.7, label=name)
ax.axvline(origin, color="0.5", ls=":", lw=1.2)
ax.axvspan(truth.ds.iloc[0], truth.ds.iloc[-1], color="tab:blue", alpha=0.06)
ax.set_xlim(origin - pd.Timedelta(hours=28), truth.ds.iloc[-1])
ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))
ax.set_xlabel("Time"); ax.set_ylabel("Power")
ax.set_title("PVOD test window 2019-05-25 | origin 2019-05-24 17:30")
ax.grid(alpha=0.25); ax.legend(loc="upper left", ncol=4, fontsize=9)
plt.tight_layout()
plt.savefig(OUT / "q1_test_window_2019-05-25.png", dpi=160)
plt.close()

for name in ["SeasonalNaive", "AutoRidge"]:
    g = win[win.model == name]
    print(name, "window MAE = %.4f, RMSE = %.4f" % (g.absolute_error.mean(), np.sqrt(g.squared_error.mean())))
print("saved", OUT / "q1_test_window_2019-05-25.png")